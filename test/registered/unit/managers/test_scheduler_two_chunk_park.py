"""Unit tests for 2-chunk short-request parking in Scheduler and PD Prefill."""

import unittest
from array import array
from collections import deque
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import (
    CustomTestCase,
    enter_scope,
    maybe_stub_sgl_kernel,
    published_topology,
)

maybe_stub_sgl_kernel()

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.environ import envs
from sglang.srt.managers.io_struct import AbortReq
from sglang.srt.managers.req_types import FINISH_ABORT
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.managers.schedule_policy import AddReqResult, SchedulePolicy
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components import request_retirer as retirer_mod
from sglang.srt.managers.scheduler_components.invariant_checker import (
    SchedulerInvariantChecker,
)
from sglang.srt.managers.scheduler_components.load_inquirer import SchedulerLoadInquirer
from sglang.srt.managers.scheduler_components.request_list import move
from sglang.srt.mem_cache.radix_cache import RadixCache
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.scheduler_test_utils import empty_request_lists

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _make_req(
    rid: str,
    uncached: int,
    *,
    cached: int = 0,
    arrived_tokens: int = 0,
) -> Req:
    req = Req(rid, "", array("q", list(range(cached + uncached))), SamplingParams())
    req.full_untruncated_fill_ids = req.origin_input_ids[:]
    req.num_matched_prefix_tokens = cached
    req.prefix_len = cached
    req.extend_end = cached
    req.arrival_processed_tokens = arrived_tokens
    req.kv.req_pool_idx = 0
    req.disagg_kv_sender = None
    req.metadata_buffer_index = -1
    req.pending_bootstrap = False
    return req


class _MiniPrefillAdder:
    """Deterministic PrefillAdder stand-in exercising Scheduler's chunk stack."""

    def __init__(self, chunk_budget: int):
        self.rem_chunk_tokens = chunk_budget
        self.chunked_req_limit = None
        self.can_run_list = []
        self.preempt_list = []
        self.new_chunked_req = None
        self.chunked_req_waits = False
        self.recorded_chunked_limits = []

    def budget_state(self):
        return (
            AddReqResult.CONTINUE
            if (self.rem_chunk_tokens or 0) > 0
            else AddReqResult.OTHER
        )

    def should_defer(self, req):
        return False

    def add_chunked_req(self, req: Req):
        self.recorded_chunked_limits.append((req.rid, self.chunked_req_limit))
        rem = len(req.full_untruncated_fill_ids) - req.prefix_len
        budget = self.rem_chunk_tokens
        if self.chunked_req_limit is not None:
            budget = min(budget, self.chunked_req_limit)
        take = min(rem, budget)
        req.extend_end = req.prefix_len + take
        self.rem_chunk_tokens -= take
        self.can_run_list.append(req)
        return req if req.extend_end < len(req.full_untruncated_fill_ids) else None

    def add_one_req(self, req: Req, *, has_chunked_req: bool, truncation_align_size):
        rem = len(req.full_untruncated_fill_ids) - req.prefix_len
        if rem <= self.rem_chunk_tokens:
            req.extend_end = req.prefix_len + rem
            self.rem_chunk_tokens -= rem
            self.can_run_list.append(req)
            return self.budget_state()
        if has_chunked_req or self.rem_chunk_tokens <= 0:
            return AddReqResult.OTHER
        take = self.rem_chunk_tokens
        req.extend_end = req.prefix_len + take
        self.rem_chunk_tokens = 0
        self.can_run_list.append(req)
        self.new_chunked_req = req
        return AddReqResult.OTHER


def _make_scheduler(chunk_size: int = 16384) -> Scheduler:
    sched = Scheduler.__new__(Scheduler)
    empty_request_lists(sched)
    sched.disaggregation_mode = DisaggregationMode.PREFILL
    sched.enable_overlap = False
    sched.enable_continuous_input_polling = False
    sched.enable_hisparse = False
    sched.result_queue = deque()
    sched.running_mbs = []
    sched.mbs = []
    sched.prefill_delayer = None
    sched.enable_hierarchical_cache = False
    sched.enable_hicache_storage = False
    sched.enable_lmcache = False
    sched.enable_unified_cache_external_linker = False
    sched.enable_lora = False
    sched.enable_priority_preemption = False
    sched.enable_priority_scheduling = False
    sched.is_hybrid_swa = False
    sched.is_mixed_chunk = False
    sched.page_size = 64
    sched.chunked_prefill_size = chunk_size
    sched.max_prefill_tokens = chunk_size
    sched.max_prefill_bs = 64
    sched.max_running_requests = 64
    sched.truncation_align_size = None
    sched.processed_tokens_counter = 32768
    sched._pending_chunked_abort_req = None
    sched.grammar_manager.has_waiting_grammars = lambda: False
    sched.min_free_slots_delayer = None
    sched.dynamic_chunk_sizer = None
    sched.disagg_prefill_bootstrap_queue = None
    sched.new_token_ratio_tracker = SimpleNamespace(current=0.7)
    sched.priority_scheduling_preemption_threshold = 0
    sched.dllm_config = None
    sched.request_retirer = None
    sched.req_to_token_pool = Mock()
    sched.token_to_kv_pool_allocator = SimpleNamespace(
        state_slots=None, pools_share_memory=False
    )
    sched.tree_cache = RadixCache.create_simulated()
    sched.tree_cache.buffer_pipeline = None
    sched.tree_cache.storage_prefetch_retries = None
    sched.model_config = Mock()
    sched.spec_algorithm = Mock()
    sched.hisparse_coordinator = None
    sched.uocr_runtime = None
    sched.mm_receiver = None
    sched.rust_server = None
    sched.beam_coordinator = Mock()
    sched.output_streamer = Mock()
    sched.ipc_channels = Mock()
    sched.req_to_metadata_buffer_idx_allocator = Mock()
    sched.last_batch = None
    sched.running_batch = SimpleNamespace(
        reqs=[],
        batch_is_full=False,
        is_empty=lambda: True,
        batch_size=lambda: 0,
    )
    sched.tp_worker = SimpleNamespace(
        model_runner=SimpleNamespace(
            attn_backend=SimpleNamespace(),
            prefill_aware_swa=False,
        )
    )
    sched.policy = SchedulePolicy(
        policy="shortest-prefill-first",
        tree_cache=sched.tree_cache,
        enable_hierarchical_cache=False,
        enable_priority_scheduling=False,
        schedule_low_priority_values_first=False,
        shortest_prefill_aging_factor=0.09,
    )
    sched.invariant_checker = Mock()
    sched._maybe_log_schedule_decision = Mock()
    sched._ack_waiting_health_checks = Mock()
    sched.get_num_allocatable_reqs = Mock(return_value=64)
    sched.load_inquirer = SchedulerLoadInquirer(
        disaggregation_mode=DisaggregationMode.PREFILL,
        server_args=Mock(),
        max_total_num_tokens=1_000_000,
        max_running_requests=64,
        pool_stats_observer=Mock(),
        tp_worker=sched.tp_worker,
        token_to_kv_pool_allocator=sched.token_to_kv_pool_allocator,
        spec_algorithm=sched.spec_algorithm,
        get_running_batch=lambda: sched.running_batch,
        get_waiting_queue=lambda: sched.waiting_queue,
        waiting_queue_prefix_matched=lambda: True,
        get_recent_cache_hit_rate=lambda: 0.0,
        get_stats=Mock(),
        get_chunked_req=lambda: sched.chunked_req,
        get_request_lists=sched.request_lists,
        get_disagg_decode_prealloc_queue=lambda: None,
        get_spec_total_num_accept_tokens=lambda: 0,
        get_spec_total_num_forward_ct=lambda: 0,
        get_total_prefill_uncached_tokens=lambda: 0,
        get_total_prefill_busy_us=lambda: 0,
        get_decode_moment_totals=lambda: (0, 0),
    )
    sched.init_request_retirer()
    return sched


class TestSchedulerTwoChunkPark(CustomTestCase):
    def setUp(self):
        enter_scope(self, published_topology(pp_size=2))

    def test_two_chunk_short_req_parks_drains_and_resumes_long_req(self):
        sched = _make_scheduler(chunk_size=16384)
        long_req = _make_req("long", 200000, cached=32768, arrived_tokens=0)
        long_req.chunks_since_last_park = 2
        short_2chunk = _make_req("short_24k", 24576, cached=0, arrived_tokens=32768)
        tiny_later = _make_req("tiny_2k", 2048, cached=0, arrived_tokens=49152)

        move([long_req], sched.chunked_reqs)
        move([short_2chunk], sched.waiting_queue)

        adders: list[_MiniPrefillAdder] = []

        def adder_factory(*_args, **_kwargs):
            a = _MiniPrefillAdder(16384)
            adders.append(a)
            return a

        def fake_init_new(reqs, *_args, chunked_req=None, **_kwargs):
            return SimpleNamespace(
                reqs=list(reqs),
                chunked_req=chunked_req,
                contains_last_prefill_chunk=False,
                hisparse_coordinator=None,
                prepare_for_extend=lambda: None,
                prefill_stats=None,
                return_logprob=False,
                input_embeds=None,
            )

        with (
            envs.SGLANG_SPF_PARK_CHUNK_SHORT_THRESHOLD.override(32768),
            envs.SGLANG_SPF_PARK_CHUNK_MAX_CHUNKS.override(2),
            envs.SGLANG_SPF_PARK_CHUNK_MAX_CONSECUTIVE.override(1),
            envs.SGLANG_SPF_PARK_CHUNK_MIN_CHUNKS_BETWEEN.override(2),
            patch.object(sched, "get_prefill_adder_class", return_value=adder_factory),
            patch(
                "sglang.srt.managers.scheduler.ScheduleBatch.init_new",
                side_effect=fake_init_new,
            ),
            patch(
                "sglang.srt.managers.scheduler.PrefillStats.from_adder",
                return_value=None,
            ),
            patch.object(sched.policy, "_compute_prefix_matches", return_value=set()),
            patch.object(Req, "init_next_round_input", lambda self, *a, **kw: None),
        ):
            # Pass 1: long_req is parked; short_24k runs chunk 1 (16k) and is
            # pushed to the front of chunked_reqs ahead of long_req.
            plan1 = sched.get_new_batch_prefill(sched.running_batch)
            self.assertEqual([r.rid for r in plan1.batch_to_run.reqs], ["short_24k"])
            self.assertIs(plan1.batch_to_run.chunked_req, short_2chunk)
            self.assertFalse(plan1.batch_to_run.contains_last_prefill_chunk)
            self.assertEqual(list(sched.chunked_reqs), [short_2chunk, long_req])
            self.assertIs(sched.chunked_req, short_2chunk)
            self.assertEqual(long_req.consecutive_chunk_parks, 1)
            self.assertEqual(long_req.chunks_since_last_park, 0)

            # Pending tokens account for BOTH stacked chunked requests.
            self.assertEqual(
                sched.load_inquirer.get_num_waiting_uncached_tokens(),
                24576 + 200000,
            )

            # Between passes: process_prefill_chunk checkpoints/sends ONLY
            # short_24k (computed), leaving parked long_req untouched.
            sent = []
            checkpointed = []

            def fake_checkpoint(req):
                checkpointed.append(req.rid)
                req.prefix_len = req.extend_end

            with (
                patch.object(
                    sched, "checkpoint_disagg_prefill", side_effect=fake_checkpoint
                ),
                patch.object(sched, "check_bootstrap", return_value=True),
                patch.object(
                    sched, "send_kv_chunk", side_effect=lambda r: sent.append(r.rid)
                ),
            ):
                sched.process_prefill_chunk(
                    last_batch=None, running_batch=sched.running_batch
                )
            self.assertEqual(checkpointed, ["short_24k"])
            self.assertEqual(sent, ["short_24k"])
            self.assertEqual(short_2chunk.prefix_len, 16384)
            self.assertEqual(long_req.prefix_len, 32768)

            # Pass 2: even with a tiny 2k request waiting, short_24k gets the
            # full chunk budget (chunked_req_limit=None), finishes its final 8k
            # chunk, moves to prefill_launched_reqs, and exposes long_req again.
            sched.processed_tokens_counter += 16384
            move([tiny_later], sched.waiting_queue)
            plan2 = sched.get_new_batch_prefill(sched.running_batch)
            self.assertEqual([r.rid for r in plan2.batch_to_run.reqs], ["short_24k"])
            self.assertIsNone(plan2.batch_to_run.chunked_req)
            self.assertTrue(plan2.batch_to_run.contains_last_prefill_chunk)
            self.assertEqual(adders[-1].recorded_chunked_limits, [("short_24k", None)])
            self.assertEqual(list(sched.chunked_reqs), [long_req])
            self.assertIn(short_2chunk, sched.prefill_launched_reqs)
            self.assertIn(tiny_later, sched.waiting_queue)

            # Pass 3: long_req immediately resumes (consecutive_chunk_parks==1
            # reached MAX_CONSECUTIVE=1), resetting its park counter.
            sched.processed_tokens_counter += 8192
            plan3 = sched.get_new_batch_prefill(sched.running_batch)
            self.assertEqual(plan3.batch_to_run.reqs[0].rid, "long")
            self.assertIs(plan3.batch_to_run.chunked_req, long_req)
            self.assertEqual(long_req.consecutive_chunk_parks, 0)
            self.assertEqual(long_req.chunks_since_last_park, 1)

    def test_abort_parked_long_req_while_short_chunked_req_is_active(self):
        sched = _make_scheduler()
        long_req = _make_req("long_parked", 200000, cached=32768)
        short_req = _make_req("short_active", 24576, cached=16384)
        move([short_req, long_req], sched.chunked_reqs)

        sched.abort_request(AbortReq(rid="long_parked"))
        with (
            patch.object(sched.request_retirer, "_detach"),
            patch.object(retirer_mod, "release_kv_cache"),
        ):
            sched.process_pending_chunked_abort()

        self.assertIsInstance(long_req.finished_reason, FINISH_ABORT)
        self.assertEqual(list(sched.chunked_reqs), [short_req])
        self.assertIsNone(short_req.finished_reason)

    def test_abort_both_stacked_chunked_reqs_drains_cleanly(self):
        sched = _make_scheduler()
        long_req = _make_req("long_parked", 200000, cached=32768)
        short_req = _make_req("short_active", 24576, cached=16384)
        move([short_req, long_req], sched.chunked_reqs)

        sched.abort_request(AbortReq(rid="short_active"))
        sched.abort_request(AbortReq(rid="long_parked"))
        with (
            patch.object(sched.request_retirer, "_detach"),
            patch.object(retirer_mod, "release_kv_cache"),
        ):
            sched.process_pending_chunked_abort()

        self.assertIsInstance(short_req.finished_reason, FINISH_ABORT)
        self.assertIsInstance(long_req.finished_reason, FINISH_ABORT)
        self.assertEqual(list(sched.chunked_reqs), [])

    def test_invariant_checker_accepts_stacked_chunked_reqs_in_pp_mbs(self):
        sched = _make_scheduler()
        long_req = _make_req("long_parked", 200000, cached=32768)
        short_req = _make_req("short_active", 24576, cached=16384)
        move([short_req, long_req], sched.chunked_reqs)

        reporter = MagicMock()
        checker = SchedulerInvariantChecker(
            disaggregation_mode=DisaggregationMode.PREFILL,
            page_size=64,
            tree_cache=sched.tree_cache,
            token_to_kv_pool_allocator=sched.token_to_kv_pool_allocator,
            req_to_token_pool=sched.req_to_token_pool,
            pool_stats_observer=Mock(),
            scheduler_stage_metrics=Mock(),
            reporter=reporter,
            get_request_lists=sched.request_lists,
            get_chunked_req=lambda: sched.chunked_req,
            get_running_batches=list,
            get_pp_mbs=lambda: [SimpleNamespace(reqs=[long_req])],
        )
        cur_batch = SimpleNamespace(reqs=[short_req])
        checker._check_request_lists(cur_batch)
        reporter.report.assert_not_called()

    def test_pp_batch_result_keeps_parked_long_req_chunking(self):
        """When PP/overlap resolves long_req's prior chunk after short_24k was
        pushed onto chunked_reqs, long_req must stay chunking (not requeued)."""
        import torch

        sched = _make_scheduler()
        sched.spec_algorithm.is_eagle.return_value = False
        sched.batch_result_processor = Mock()
        sched.batch_result_processor.snapshot_auxiliary_output_starts.return_value = (
            None
        )
        sched.metrics_reporter = Mock()
        sched.maybe_send_health_check_signal = Mock()
        sched.optimistic_release_and_requeue = Mock()

        long_req = _make_req("long_parked", 200000, cached=32768)
        long_req.inflight_steps = 1
        short_req = _make_req("short_active", 24576, cached=16384)
        move([short_req, long_req], sched.chunked_reqs)
        self.assertIs(sched.chunked_req, short_req)

        batch = SimpleNamespace(
            reqs=[long_req],
            chunked_req=long_req,
            spec_info=None,
            prefill_stats=None,
            dp_cooperation_info=None,
        )
        result = SimpleNamespace(
            logits_output=None,
            next_token_ids=torch.tensor([42], dtype=torch.int64),
            extend_input_len_per_req=None,
            extend_logprob_start_len_per_req=None,
            copy_done=None,
            auxiliary_host_output=None,
            routed_experts_output=None,
            indexer_topk_output=None,
            kv_weight_version_record=None,
            next_draft_input=None,
            can_run_cuda_graph=False,
        )
        sched.process_batch_result_disagg_prefill(batch, result)

        sched.optimistic_release_and_requeue.assert_not_called()
        self.assertEqual(list(sched.chunked_reqs), [short_req, long_req])


if __name__ == "__main__":
    unittest.main()
