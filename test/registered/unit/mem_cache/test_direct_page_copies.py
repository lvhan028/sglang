"""Merged host-to-device page copies: where they land, and that the forward waits for them."""

import ctypes
import time
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
from sgl_kernel.kvcacheio import transfer_kv_per_layer_direct_pf_lf

from sglang.srt.environ import envs
from sglang.srt.managers.cache_controller import LayerDoneCounter
from sglang.srt.managers.tp_worker import TpModelWorker
from sglang.srt.mem_cache.pool_host import direct_pages
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b", runner_config="1-gpu-small")


class TestCopyMergedPages(CustomTestCase):
    def test_memcpy_2d_argtypes_match_cuda_runtime_signature(self):
        fn = direct_pages._memcpy_2d_async()
        self.assertIsNotNone(fn)
        self.assertEqual(
            list(fn.argtypes),
            [
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_size_t,
                ctypes.c_size_t,
                ctypes.c_int,
                ctypes.c_void_p,
            ],
        )

    def test_merged_copies_match_page_by_page_copies(self):
        """Only pages that follow each other on both sides share a strided copy; a short
        run, a reversed run and pages adjacent on one side only still reach their rows.
        Indices address pages (page size 1) or the tokens of a page (page size 64),
        including non-page-aligned device start offsets."""
        generator = torch.Generator().manual_seed(0)
        # Host pages are [page, layer, token, byte]; a copy moves whole pages of one layer.
        layers, tokens_per_page, row = 3, 64, 576
        src = torch.randint(
            0,
            256,
            (6000, layers, tokens_per_page, row),
            dtype=torch.uint8,
            generator=generator,
        ).pin_memory()
        # A long run, a run too short to merge, a run in reverse order, pairs adjacent on
        # one side only, single pages, and a second long run.
        host_pages = torch.cat(
            [
                torch.arange(100, 350),
                torch.arange(500, 503),
                torch.tensor([700, 699, 698]),
                torch.tensor([2000, 2001]),
                torch.tensor([2100, 2300]),
                torch.tensor([10, 4999]),
                torch.arange(4000, 4080),
            ]
        )
        device_pages = torch.cat(
            [
                torch.arange(300, 550),
                torch.arange(1000, 1003),
                torch.tensor([1200, 1199, 1198]),
                torch.tensor([1500, 1700]),
                torch.tensor([1600, 1601]),
                torch.tensor([10, 4999]),
                torch.arange(2000, 2080),
            ]
        )
        memcpy_2d = direct_pages._memcpy_2d_async()
        for page_size, dst_token_shift in ((1, 0), (tokens_per_page, 0), (tokens_per_page, 17)):
            with self.subTest(page_size=page_size, dst_token_shift=dst_token_shift):
                # Page size 1 addresses page rows; page size 64 addresses tokens.
                tokens = torch.arange(page_size)
                src_indices = (host_pages[:, None] * page_size + tokens).flatten()
                dst_indices = (
                    device_pages[:, None] * page_size + dst_token_shift + tokens
                ).flatten()
                dst_rows = 5000 if page_size == 1 else 5000 * page_size + dst_token_shift
                dst_row_tokens = tokens_per_page // page_size
                expected = torch.zeros(
                    dst_rows, dst_row_tokens, row, dtype=torch.uint8, device="cuda"
                )
                actual = torch.zeros_like(expected)
                strided_rows = []

                def counting_memcpy_2d():
                    def counted(*args):
                        strided_rows.append(args[5])
                        return memcpy_2d(*args)

                    return counted

                with torch.cuda.stream(torch.cuda.Stream()):
                    direct_pages._copy_pages(
                        src,
                        expected,
                        src_indices,
                        dst_indices,
                        layer_id=1,
                        page_size=page_size,
                        copy_pages=transfer_kv_per_layer_direct_pf_lf,
                    )
                    with patch.object(
                        direct_pages, "_memcpy_2d_async", counting_memcpy_2d
                    ):
                        with direct_pages.track_merged_page_copies() as tracker:
                            direct_pages._copy_merged_pages(
                                src,
                                actual,
                                src_indices,
                                dst_indices,
                                layer_id=1,
                                page_size=page_size,
                                copy_pages=transfer_kv_per_layer_direct_pf_lf,
                            )
                torch.cuda.synchronize()

                self.assertTrue(tracker.merged)
                self.assertTrue(torch.equal(actual, expected))
                self.assertEqual(strided_rows, [250, 80])

    def test_track_merged_page_copies_fragmented_mixed_and_missing_symbol(self):
        """Merged-copy tracking distinguishes merged, fragmented, mixed, and
        missing-symbol loads without overwriting an earlier layer's True."""
        layers, tokens_per_page, row = 2, 64, 128
        src = torch.zeros(
            (64, layers, tokens_per_page, row), dtype=torch.uint8
        ).pin_memory()
        dst = torch.zeros((64 * tokens_per_page, 1, row), dtype=torch.uint8, device="cuda")
        tokens = torch.arange(tokens_per_page)

        # Fragmented (< 16 consecutive pages): tracker stays False.
        frag_pages = torch.arange(0, 20, 2)
        frag_idx = (frag_pages[:, None] * tokens_per_page + tokens).flatten()
        # Merged (>= 16 consecutive pages): tracker becomes True.
        contig_pages = torch.arange(0, 20)
        contig_idx = (contig_pages[:, None] * tokens_per_page + tokens).flatten()

        direct_pages.merge_page_copies.cache_clear()
        try:
            with (
                envs.SGLANG_OPT_HICACHE_MERGE_PAGE_COPIES.override(True),
                torch.cuda.stream(torch.cuda.Stream()),
            ):
                with direct_pages.track_merged_page_copies() as frag_tracker:
                    direct_pages.copy_pages_direct(
                        src,
                        dst,
                        frag_idx,
                        frag_idx,
                        layer_id=0,
                        page_size=tokens_per_page,
                        copy_pages=transfer_kv_per_layer_direct_pf_lf,
                    )
                self.assertFalse(frag_tracker.merged)

                # Mixed: layer 0 merges, layer 1 is fragmented -> tracker stays True.
                with direct_pages.track_merged_page_copies() as mixed_tracker:
                    direct_pages.copy_pages_direct(
                        src,
                        dst,
                        contig_idx,
                        contig_idx,
                        layer_id=0,
                        page_size=tokens_per_page,
                        copy_pages=transfer_kv_per_layer_direct_pf_lf,
                    )
                    direct_pages.copy_pages_direct(
                        src,
                        dst,
                        frag_idx,
                        frag_idx,
                        layer_id=1,
                        page_size=tokens_per_page,
                        copy_pages=transfer_kv_per_layer_direct_pf_lf,
                    )
                self.assertTrue(mixed_tracker.merged)

                # Missing symbol: caches negative lookup after CUDA init and keeps
                # tracker False without crashing.
                direct_pages._reset_memcpy_2d_cache()
                try:
                    with patch.object(
                        direct_pages,
                        "_load_memcpy_2d_async",
                        side_effect=AttributeError("no cudaMemcpy2DAsync"),
                    ) as loader:
                        with direct_pages.track_merged_page_copies() as miss_tracker:
                            for lid in (0, 1):
                                direct_pages.copy_pages_direct(
                                    src,
                                    dst,
                                    contig_idx,
                                    contig_idx,
                                    layer_id=lid,
                                    page_size=tokens_per_page,
                                    copy_pages=transfer_kv_per_layer_direct_pf_lf,
                                )
                    self.assertFalse(miss_tracker.merged)
                    # Cached negatively after first initialized-CUDA lookup.
                    self.assertEqual(loader.call_count, 1)
                finally:
                    direct_pages._reset_memcpy_2d_cache()
        finally:
            direct_pages.merge_page_copies.cache_clear()
        torch.cuda.synchronize()

    def test_forward_stream_waits_only_when_slot_actually_merged_and_resets_across_ring(
        self,
    ):
        """The stream waits for finish_event only when the native LayerDoneCounter
        slot recorded actual merged 2D copies; update_producer resets the slot
        across the 3-slot ring, and non-LayerDoneCounter counters never crash."""
        counter = LayerDoneCounter(num_layers=2)
        worker = SimpleNamespace(hicache_layer_transfer_counter=counter)
        copies, forward = torch.cuda.Stream(), torch.cuda.Stream()

        # Cycle through all 3 slots + wrap around slot 0: merged -> fragmented ->
        # merged -> wrap to slot 0 fragmented (must reset has_merged_copies=False!).
        for step, (merged, consumer_override, expects_wait) in enumerate(
            (
                (True, None, True),
                (False, None, False),
                (True, -1, False),
                (False, None, False),
            )
        ):
            with self.subTest(step=step, merged=merged, consumer=consumer_override):
                slot = counter.update_producer()
                # update_producer must clear any stale flag from the previous wrap.
                self.assertFalse(counter.events[slot].has_merged_copies)
                counter.events[slot].has_merged_copies = merged
                with torch.cuda.stream(copies):
                    torch.cuda._sleep(800_000_000)  # about 0.4 s of copies still to run
                    counter.events[slot].complete(1)
                idx = slot if consumer_override is None else consumer_override
                with torch.cuda.stream(forward):
                    TpModelWorker.set_hicache_consumer(worker, idx)
                start = time.perf_counter()
                forward.synchronize()
                self.assertEqual(time.perf_counter() - start > 0.2, expects_wait)
                copies.synchronize()

        # Non-LayerDoneCounter (External Linker LayerWiseLoadCounter / FlexKV):
        # set_consumer is called cleanly with no .events / .finish_event access.
        ext_counter = SimpleNamespace(set_consumer=MagicMock())
        ext_worker = SimpleNamespace(hicache_layer_transfer_counter=ext_counter)
        TpModelWorker.set_hicache_consumer(ext_worker, 0)
        ext_counter.set_consumer.assert_called_once_with(0)

    def test_size_aware_min_pages_threshold_and_env_override(self):
        with envs.SGLANG_OPT_HICACHE_MERGE_MIN_PAGES.override(None):
            self.assertEqual(direct_pages.min_pages_for_merge(36864, is_d2h=False), 24)
            self.assertEqual(direct_pages.min_pages_for_merge(36864, is_d2h=True), 56)
            self.assertEqual(direct_pages.min_pages_for_merge(4352, is_d2h=False), 8)
            self.assertEqual(direct_pages.min_pages_for_merge(4352, is_d2h=True), 10)
            self.assertEqual(direct_pages.min_pages_for_merge(8192, is_d2h=False), 8)
            self.assertEqual(direct_pages.min_pages_for_merge(8192, is_d2h=True), 10)
        with envs.SGLANG_OPT_HICACHE_MERGE_MIN_PAGES.override(4):
            self.assertEqual(direct_pages.min_pages_for_merge(36864, is_d2h=False), 4)
            self.assertEqual(direct_pages.min_pages_for_merge(4352, is_d2h=True), 4)

    def test_jit_direct_batch_copy_h2d_and_d2h_all_layer_bit_exact(self):
        """0-SM C++ cudaMemcpy3DBatchAsync + cudaMemcpyBatchAsync hybrid matches
        sgl-kernel direct transfer bit-for-bit on both H2D and D2H across MLA
        (36 KB, page_size=64, shifted) and FP4 Indexer (4.35 KB, page_size=1) shapes."""
        from sgl_kernel.kvcacheio import transfer_kv_all_layer_direct_lf_pf

        from sglang.kernels.ops.kvcache.direct_batch_copy import (
            copy_pages_direct_batch,
        )

        gen = torch.Generator().manual_seed(42)
        host_pages = torch.cat(
            [
                torch.arange(10, 74),  # run=64 (>=20 and >=8)
                torch.arange(100, 112),  # run=12 (>=8, >=10, <20 -> tests size-aware split)
                torch.arange(200, 203),  # run=3 (short)
                torch.tensor([300, 299, 298]),  # reversed (short)
                torch.tensor([400, 401, 410, 411]),  # pairs (short)
                torch.arange(500, 521),  # run=21 (>=20)
            ]
        )
        dev_pages = torch.cat(
            [
                torch.arange(5, 69),
                torch.arange(90, 102),
                torch.arange(150, 153),
                torch.tensor([250, 249, 248]),
                torch.tensor([310, 320, 330, 331]),
                torch.arange(400, 421),
            ]
        )

        cases = [
            # (layers, page_size, row_bytes, dst_shift, idx_dtype)
            (3, 64, 576, 17, torch.int64),  # K3.1 FP8 MLA
            (3, 1, 4352, 0, torch.int64),  # K3.1 FP4 DSA Indexer
            (3, 1, 4352, 0, torch.int32),  # int32 indices
        ]
        for layers, page_size, row_bytes, dst_shift, idx_dtype in cases:
            with self.subTest(
                layers=layers, page_size=page_size, row_bytes=row_bytes, dtype=idx_dtype
            ):
                host_src = torch.randint(
                    0,
                    256,
                    (600, layers, page_size, row_bytes),
                    dtype=torch.uint8,
                    generator=gen,
                ).pin_memory()
                dev_rows = 500 * page_size + dst_shift
                dev_ref = [
                    torch.zeros((dev_rows, row_bytes), dtype=torch.uint8, device="cuda")
                    for _ in range(layers)
                ]
                dev_actual = [torch.zeros_like(t) for t in dev_ref]

                tokens = torch.arange(page_size)
                h_idx = (host_pages[:, None] * page_size + tokens).flatten().to(idx_dtype)
                d_idx = (
                    (dev_pages[:, None] * page_size + dst_shift + tokens)
                    .flatten()
                    .to(idx_dtype)
                )
                page_bytes = page_size * row_bytes

                stream = torch.cuda.Stream()
                with torch.cuda.stream(stream):
                    # H2D reference vs C++ JIT all-layer
                    for lid in range(layers):
                        transfer_kv_per_layer_direct_pf_lf(
                            src_ptrs=[host_src],
                            dst_ptrs=[dev_ref[lid]],
                            src_indices=h_idx.to(torch.int64),
                            dst_indices=d_idx.to(torch.int64),
                            layer_id=lid,
                            page_size=page_size,
                        )
                    merged_h2d = copy_pages_direct_batch(
                        host_tensor=host_src,
                        dev_tensors=dev_actual,
                        host_indices=h_idx,
                        dev_indices=d_idx,
                        start_layer_id=0,
                        page_size=page_size,
                        min_pages_for_3d=direct_pages.min_pages_for_merge(
                            page_bytes, is_d2h=False
                        ),
                        max_pages_per_op=32,  # also exercises chunk splitting of run=64
                        is_d2h=False,
                    )
                stream.synchronize()
                self.assertIsNotNone(merged_h2d)
                self.assertGreater(merged_h2d, 0)
                for lid in range(layers):
                    self.assertTrue(torch.equal(dev_actual[lid], dev_ref[lid]))

                # D2H reference vs C++ JIT all-layer via copy_pages_direct_all_layer
                host_ref = torch.zeros_like(host_src).pin_memory()
                host_actual = torch.zeros_like(host_src).pin_memory()
                direct_pages.merge_page_copies.cache_clear()
                try:
                    with (
                        envs.SGLANG_OPT_HICACHE_MERGE_PAGE_COPIES.override(True),
                        torch.cuda.stream(stream),
                    ):
                        transfer_kv_all_layer_direct_lf_pf(
                            src_ptrs=dev_ref,
                            dst_ptrs=[host_ref],
                            src_indices=d_idx.to(torch.int64),
                            dst_indices=h_idx.to(torch.int64),
                            page_size=page_size,
                        )
                        direct_pages.copy_pages_direct_all_layer(
                            host_tensor=host_actual,
                            dev_tensors=dev_ref,
                            host_indices=h_idx,
                            dev_indices=d_idx,
                            page_size=page_size,
                            is_d2h=True,
                            fallback=lambda: self.fail("should not fall back on CUDA"),
                        )
                finally:
                    direct_pages.merge_page_copies.cache_clear()
                stream.synchronize()
                self.assertTrue(torch.equal(host_actual, host_ref))


if __name__ == "__main__":
    unittest.main()
