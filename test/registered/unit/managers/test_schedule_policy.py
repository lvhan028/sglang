import unittest
from array import array
from unittest.mock import patch

from sglang.srt.managers.schedule_batch import Req
from sglang.srt.managers.schedule_policy import (
    CacheAgnosticPolicy,
    CacheAwarePolicy,
    SchedulePolicy,
)
from sglang.srt.mem_cache.radix_cache import RadixCache
from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _make_req(rid, origin_input_text, origin_input_ids, sampling_params=None, **kwargs):
    if sampling_params is None:
        sampling_params = SamplingParams()
    return Req(
        rid,
        origin_input_text,
        array("q", origin_input_ids),
        sampling_params,
        **kwargs,
    )


class TestSchedulePolicyHRRN(CustomTestCase):
    def test_calc_priority_hrrn(self):
        """HRRN sorts by response ratio (waited_tokens / uncached_tokens).

        With three fresh reqs (waited_tokens = 0 for all), the ratio is 0 / uncached for each,
        and stable sort keeps original order among equal keys -- effectively pure SUF via the
        rid tie-breaker is avoided, so we set a non-zero arrival snapshot on some reqs to exercise
        the aging half of the formula.
        """
        tree_cache = RadixCache.create_simulated()

        # r_short: small uncached, just arrived (waited=0)
        # r_long:  large uncached, just arrived (waited=0)
        # r_aged:  medium uncached, arrived long ago (waited>>0)
        r_short = _make_req("short", "a", [1])
        r_long = _make_req("long", "a" * 10, list(range(10)))
        r_aged = _make_req("aged", "a" * 3, [1, 2, 3])

        # Fresh reqs arrived with the counter still at 0.
        r_short.arrival_processed_tokens = 0
        r_long.arrival_processed_tokens = 0
        r_aged.arrival_processed_tokens = 0

        waiting_queue = [r_long, r_aged, r_short]

        policy = SchedulePolicy(
            policy="hrrn",
            tree_cache=tree_cache,
            enable_hierarchical_cache=True,
            enable_priority_scheduling=False,
            schedule_low_priority_values_first=False,
        )
        # processed_tokens=1000 -> waited_tokens is 1000 for every req here.
        # Ratios: short = 1000/1 = 1000; aged = 1000/3 ~= 333; long = 1000/10 = 100.
        # Highest ratio first -> short, aged, long.
        waiting_queue = policy.calc_priority(waiting_queue, processed_tokens=1000)

        self.assertEqual(waiting_queue[0].rid, "short")
        self.assertEqual(waiting_queue[1].rid, "aged")
        self.assertEqual(waiting_queue[2].rid, "long")

    def test_calc_priority_hrrn_aging_overtakes_short(self):
        """A long request that has waited enough should overtake a
        just-arrived short request."""
        tree_cache = RadixCache.create_simulated()

        r_long_old = _make_req("long_old", "a" * 100, list(range(100)))
        r_short_new = _make_req("short_new", "a", [1])

        # long_old arrived at counter=0 and has been waiting; short_new
        # just arrived (its snapshot equals the current counter).
        r_long_old.arrival_processed_tokens = 0
        r_short_new.arrival_processed_tokens = 100000

        waiting_queue = [r_short_new, r_long_old]

        policy = SchedulePolicy(
            policy="hrrn",
            tree_cache=tree_cache,
            enable_hierarchical_cache=True,
            enable_priority_scheduling=False,
            schedule_low_priority_values_first=False,
        )
        # processed_tokens=100000 -> long_old.waited = 100000, ratio = 100000/100 = 1000.
        #                            short_new.waited = 0, ratio = 0.
        # long_old should now be first.
        waiting_queue = policy.calc_priority(waiting_queue, processed_tokens=100000)

        self.assertEqual(waiting_queue[0].rid, "long_old")
        self.assertEqual(waiting_queue[1].rid, "short_new")

    def test_calc_priority_hrrn_cached_length_affects_order(self):
        """Cached prefix length shortens uncached, so reqs with the same input
        length can sort differently by HRRN. Also verifies rid tie-break for
        equal-ratio reqs.

        Uses _sort_by_hrrn directly to bypass the prefix-match pass inside
        calc_priority, which would overwrite num_matched_prefix_tokens.
        """
        r_more_cached = _make_req("a", "x" * 100, list(range(100)))
        r_less_cached = _make_req("b", "x" * 100, list(range(100)))
        r_tie = _make_req("c", "x" * 100, list(range(100)))

        # r_more_cached: 90 cached -> uncached = 10 -> ratio = 1000 / 10 = 100.
        # r_less_cached:  0 cached -> uncached = 100 -> ratio = 1000 / 100 = 10.
        # r_tie:          0 cached -> uncached = 100 -> ratio = 1000 / 100 = 10 (ties with r_less_cached; rid "b" < "c").
        r_more_cached.num_matched_prefix_tokens = 90
        r_less_cached.num_matched_prefix_tokens = 0
        r_tie.num_matched_prefix_tokens = 0
        r_more_cached.arrival_processed_tokens = 0
        r_less_cached.arrival_processed_tokens = 0
        r_tie.arrival_processed_tokens = 0

        waiting_queue = [r_tie, r_less_cached, r_more_cached]
        SchedulePolicy._sort_by_hrrn(waiting_queue, set(), processed_tokens=1000)

        self.assertEqual(waiting_queue[0].rid, "a")
        self.assertEqual(waiting_queue[1].rid, "b")
        self.assertEqual(waiting_queue[2].rid, "c")


class TestShortestPrefillFirst(CustomTestCase):
    def setUp(self):
        # The chunk reservation reads the encoder replay flag.
        override = get_context().override_server_args()
        override.install()
        self.addCleanup(override.restore)
        self.policy = SchedulePolicy(
            policy="shortest-prefill-first",
            tree_cache=RadixCache.create_simulated(),
            enable_hierarchical_cache=True,
            enable_priority_scheduling=False,
            schedule_low_priority_values_first=False,
        )

    def make_req(self, rid, uncached, *, cached=0, arrived=0):
        req = _make_req(rid, "", list(range(uncached + cached)))
        req.full_untruncated_fill_ids = req.origin_input_ids[:]
        req.num_matched_prefix_tokens = cached
        req.prefix_len = cached
        req.time_stats.wait_queue_entry_time = arrived
        return req

    def test_calc_priority_uses_uncached_work(self):
        cached = self.make_req("cached", 16, cached=4096)
        short = self.make_req("short", 32)
        long = self.make_req("long", 1024)
        queue = [long, short, cached]
        with patch.object(self.policy, "_compute_prefix_matches", return_value=set()):
            queue = self.policy.calc_priority(queue)
        self.assertEqual([req.rid for req in queue], ["cached", "short", "long"])

    def test_equal_work_uses_arrival_time(self):
        older = self.make_req("z", 32, arrived=1)
        newer = self.make_req("a", 32, arrived=2)
        queue = [newer, older]
        self.policy._sort_by_shortest_prefill(queue, set(), processed_tokens=0)
        self.assertEqual(queue, [older, newer])

    def test_duplicate_prefix_is_deprioritized(self):
        duplicate = self.make_req("duplicate", 1)
        other = self.make_req("other", 1024)
        queue = [duplicate, other]
        with patch.object(
            self.policy, "_compute_prefix_matches", return_value={duplicate.rid}
        ):
            queue = self.policy.calc_priority(queue)
        self.assertEqual(queue, [other, duplicate])

    def test_shared_prefix_holds_the_longer_request_not_the_shorter(self):
        # long and short share 32 tokens, the dedupe threshold.
        shared = list(range(32))
        long = _make_req("long", "", shared + list(range(1000, 5000)))
        other = _make_req("other", "", list(range(20000, 26000)))
        short = _make_req("short", "", shared + list(range(9000, 9393)))
        for arrived, req in enumerate([long, other, short]):
            req.full_untruncated_fill_ids = req.origin_input_ids[:]
            req.time_stats.wait_queue_entry_time = arrived
        queue = self.policy.calc_priority([long, other, short])
        self.assertEqual([req.rid for req in queue], ["short", "other", "long"])

    def test_retracted_output_is_part_of_uncached_work(self):
        replay = self.make_req("replay", 16, cached=1024)
        replay.output_ids.extend([0] * 64)
        short = self.make_req("short", 32)
        queue = [replay, short]
        self.policy._sort_by_shortest_prefill(queue, set(), processed_tokens=0)
        self.assertEqual(queue, [short, replay])

    def test_chunk_limit_reserves_complete_short_prefills(self):
        continuation = self.make_req("continuation", 16384)
        waiting = [self.make_req("a", 512), self.make_req("b", 1024)]
        self.assertEqual(
            self.policy.shortest_prefill_chunk_limit(
                continuation, waiting, 4096, 256, processed_tokens=0
            ),
            2560,
        )

    def test_reservation_rounds_to_pages_and_keeps_continuation_progress(self):
        continuation = self.make_req("continuation", 16384)
        self.assertEqual(
            self.policy.shortest_prefill_chunk_limit(
                continuation,
                [self.make_req("short", 257)],
                4096,
                256,
                processed_tokens=0,
            ),
            3584,
        )
        self.assertEqual(
            self.policy.shortest_prefill_chunk_limit(
                continuation,
                [self.make_req("short", 3840)],
                4096,
                256,
                processed_tokens=0,
            ),
            256,
        )

    def test_no_reservation_when_request_cannot_fit_or_is_not_shorter(self):
        continuation = self.make_req("continuation", 8192)
        for waiting, budget in [
            ([], 4096),
            ([self.make_req("same", 8192)], 4096),
            ([self.make_req("too-large", 4096)], 4096),
            ([self.make_req("short", 1)], 256),
        ]:
            with self.subTest(budget=budget, waiting=[req.rid for req in waiting]):
                self.assertIsNone(
                    self.policy.shortest_prefill_chunk_limit(
                        continuation, waiting, budget, 256, processed_tokens=0
                    )
                )

    def test_other_policy_keeps_normal_chunk_limit(self):
        self.policy.policy = CacheAwarePolicy.HRRN
        self.assertIsNone(
            self.policy.shortest_prefill_chunk_limit(
                self.make_req("continuation", 8192),
                [self.make_req("short", 512)],
                4096,
                256,
                processed_tokens=0,
            )
        )

    def test_staged_storage_prefix_counts_as_cached(self):
        # A buffer-mode storage hit stays outside the tree until admission.
        staged = self.make_req("staged", 4096, cached=512)
        short = self.make_req("short", 1024)
        tree_cache = self.policy.tree_cache
        staged_end = {staged.cache_request_handle: 4600}
        with (
            patch.object(
                tree_cache, "can_poll_prefetch_progress", return_value=True
            ) as can_poll,
            patch.object(tree_cache, "poll_prefetch_progress", create=True) as poll,
            patch.object(
                tree_cache,
                "staged_storage_prefix_end",
                side_effect=lambda handle: staged_end.get(handle, 0),
            ),
        ):
            queue = [short, staged]
            self.policy.poll_storage_prefetches(queue)
            self.policy._sort_by_shortest_prefill(queue, set(), processed_tokens=0)
            self.assertEqual(queue, [staged, short])
            self.assertEqual(
                self.policy.shortest_prefill_chunk_limit(
                    self.make_req("continuation", 16384),
                    [staged],
                    4096,
                    256,
                    processed_tokens=0,
                ),
                3840,
            )
            # Neither a stop policy that polling would cut short nor another
            # schedule policy polls.
            can_poll.return_value = False
            self.policy.poll_storage_prefetches(queue)
            can_poll.return_value = True
            self.policy.policy = CacheAgnosticPolicy.FCFS
            self.policy.poll_storage_prefetches(queue)
        poll.assert_called_once_with(
            [short.cache_request_handle, staged.cache_request_handle]
        )

    def test_aging_promotes_waiting_long_requests(self):
        policy = SchedulePolicy(
            policy="shortest-prefill-first",
            tree_cache=RadixCache.create_simulated(),
            enable_hierarchical_cache=True,
            enable_priority_scheduling=False,
            schedule_low_priority_values_first=False,
            shortest_prefill_aging_factor=0.5,
        )
        old_long = self.make_req("old_long", 1000)
        new_short = self.make_req("new_short", 10)
        new_short.arrival_processed_tokens = 3000
        queue = [new_short, old_long]
        # Rank = uncached work - 0.5 * prefill tokens processed while waiting.
        policy._sort_by_shortest_prefill(queue, set(), processed_tokens=1000)
        self.assertEqual(queue, [new_short, old_long])
        policy._sort_by_shortest_prefill(queue, set(), processed_tokens=3000)
        self.assertEqual(queue, [old_long, new_short])

        continuation = self.make_req("continuation", 16384)
        self.assertEqual(
            policy.shortest_prefill_chunk_limit(
                continuation, [new_short], 4096, 256, processed_tokens=3000
            ),
            3840,
        )
        fresh_short = self.make_req("fresh_short", 10)
        fresh_short.arrival_processed_tokens = 40000
        self.assertIsNone(
            policy.shortest_prefill_chunk_limit(
                continuation, [fresh_short], 4096, 256, processed_tokens=40000
            )
        )

    def test_invalid_aging_factor_is_rejected(self):
        for schedule_policy, factor in [
            ("shortest-prefill-first", -0.5),
            ("shortest-prefill-first", float("nan")),
            ("shortest-prefill-first", float("inf")),
            ("fcfs", 0.5),
        ]:
            with self.subTest(policy=schedule_policy, factor=factor):
                with self.assertRaises(ValueError):
                    SchedulePolicy(
                        policy=schedule_policy,
                        tree_cache=RadixCache.create_simulated(),
                        enable_hierarchical_cache=True,
                        enable_priority_scheduling=False,
                        schedule_low_priority_values_first=False,
                        shortest_prefill_aging_factor=factor,
                    )


class TestShortestPrefillChunkPark(CustomTestCase):
    """Tests for explicit chunk-level parking of long chunked prefills for short
    waiting requests under SHORTEST_PREFILL_FIRST."""

    def setUp(self):
        self.policy = SchedulePolicy(
            policy="shortest-prefill-first",
            tree_cache=RadixCache.create_simulated(),
            enable_hierarchical_cache=True,
            enable_priority_scheduling=False,
            schedule_low_priority_values_first=False,
            shortest_prefill_aging_factor=0.25,
        )

    def make_req(
        self, rid: str, uncached: int, *, cached: int = 0, arrived_tokens: int = 0
    ):
        req = _make_req(rid, "", list(range(cached + uncached)))
        req.full_untruncated_fill_ids = req.origin_input_ids[:]
        req.num_matched_prefix_tokens = cached
        req.prefix_len = cached
        req.extend_end = cached
        req.arrival_processed_tokens = arrived_tokens
        return req

    def test_disabled_by_default_and_for_other_policies(self):
        long_req = self.make_req("long", 262144, cached=16384)
        short_req = self.make_req("short", 4096)
        self.assertFalse(
            self.policy.should_park_chunked_req(
                long_req, [short_req], processed_tokens=0, chunk_budget=16384
            )
        )
        from sglang.srt.environ import envs

        with envs.SGLANG_SPF_PARK_CHUNK_SHORT_THRESHOLD.override(8192):
            self.policy.policy = CacheAwarePolicy.HRRN
            self.assertFalse(
                self.policy.should_park_chunked_req(
                    long_req, [short_req], processed_tokens=0, chunk_budget=16384
                )
            )
            self.policy.policy = CacheAgnosticPolicy.FCFS
            self.assertFalse(
                self.policy.should_park_chunked_req(
                    long_req, [short_req], processed_tokens=0, chunk_budget=16384
                )
            )

    def test_parks_for_short_req_and_respects_threshold_aging_and_starvation_cap(self):
        from sglang.srt.environ import envs

        long_req = self.make_req("long", 262144, cached=16384, arrived_tokens=0)
        short_req = self.make_req("short", 4096, arrived_tokens=16384)
        medium_req = self.make_req("med", 32768, arrived_tokens=16384)

        with (
            envs.SGLANG_SPF_PARK_CHUNK_SHORT_THRESHOLD.override(8192),
            envs.SGLANG_SPF_PARK_CHUNK_MAX_CONSECUTIVE.override(2),
        ):
            # Short request (<= 8192) parks long_req.
            self.assertTrue(
                self.policy.should_park_chunked_req(
                    long_req, [short_req], processed_tokens=16384, chunk_budget=16384
                )
            )
            # Medium request (> 8192) alone does NOT park long_req.
            self.assertFalse(
                self.policy.should_park_chunked_req(
                    long_req, [medium_req], processed_tokens=16384, chunk_budget=16384
                )
            )
            # Chunked req whose own remaining work is already <= threshold is NOT parked.
            short_tail = self.make_req("tail", 4096, cached=262144)
            self.assertFalse(
                self.policy.should_park_chunked_req(
                    short_tail, [short_req], processed_tokens=16384, chunk_budget=16384
                )
            )
            # Consecutive park cap prevents starvation.
            self.policy.record_chunk_park(long_req)
            self.assertTrue(
                self.policy.should_park_chunked_req(
                    long_req, [short_req], processed_tokens=20480, chunk_budget=16384
                )
            )
            self.policy.record_chunk_park(long_req)
            self.assertFalse(
                self.policy.should_park_chunked_req(
                    long_req, [short_req], processed_tokens=24576, chunk_budget=16384
                )
            )
            # Resuming resets the consecutive park counter.
            self.policy.reset_chunk_park(long_req)
            self.assertTrue(
                self.policy.should_park_chunked_req(
                    long_req, [short_req], processed_tokens=40960, chunk_budget=16384
                )
            )
            # Aging: once long_req has waited long enough to outrank fresh short_req,
            # parking stops (remaining=262144, aging=0.25 -> at 1,100,000 tokens rank=-12856 < 4096).
            fresh_short = self.make_req("fresh", 4096, arrived_tokens=1_100_000)
            self.assertFalse(
                self.policy.should_park_chunked_req(
                    long_req,
                    [fresh_short],
                    processed_tokens=1_100_000,
                    chunk_budget=16384,
                )
            )

    def test_parked_chunk_candidate_actions(self):
        from sglang.srt.environ import envs

        long_req = self.make_req("long", 262144, cached=16384, arrived_tokens=0)
        aged_medium = self.make_req("aged_med", 32768, arrived_tokens=0)
        short_req = self.make_req("short", 4096, arrived_tokens=16384)
        huge_req = self.make_req("huge", 524288, arrived_tokens=16384)

        with envs.SGLANG_SPF_PARK_CHUNK_SHORT_THRESHOLD.override(8192):
            self.assertEqual(
                self.policy.parked_chunk_candidate_action(
                    aged_medium, long_req, processed_tokens=16384
                ),
                "skip",
            )
            self.assertEqual(
                self.policy.parked_chunk_candidate_action(
                    short_req, long_req, processed_tokens=16384
                ),
                "admit",
            )
            self.assertEqual(
                self.policy.parked_chunk_candidate_action(
                    huge_req, long_req, processed_tokens=16384
                ),
                "stop",
            )

    def test_min_chunks_between_parks_enforces_periodic_batched_parking(self):
        from sglang.srt.environ import envs

        long_req = self.make_req("long", 262144, cached=16384, arrived_tokens=0)
        short_req = self.make_req("short", 4096, arrived_tokens=16384)
        with (
            envs.SGLANG_SPF_PARK_CHUNK_SHORT_THRESHOLD.override(16384),
            envs.SGLANG_SPF_PARK_CHUNK_MAX_CONSECUTIVE.override(1),
            envs.SGLANG_SPF_PARK_CHUNK_MIN_CHUNKS_BETWEEN.override(2),
        ):
            # Initial chunk (1 chunk done) < min_chunks(2): must run 2nd chunk first.
            self.assertFalse(
                self.policy.should_park_chunked_req(
                    long_req, [short_req], processed_tokens=16384, chunk_budget=16384
                )
            )
            self.policy.reset_chunk_park(long_req)
            # After 2nd chunk, parking is allowed once.
            self.assertTrue(
                self.policy.should_park_chunked_req(
                    long_req, [short_req], processed_tokens=32768, chunk_budget=16384
                )
            )
            self.policy.record_chunk_park(long_req)
            self.assertFalse(
                self.policy.should_park_chunked_req(
                    long_req, [short_req], processed_tokens=36864, chunk_budget=16384
                )
            )
            # Running 1 chunk resets consecutive parks, but still needs 2nd chunk.
            self.policy.reset_chunk_park(long_req)
            self.assertFalse(
                self.policy.should_park_chunked_req(
                    long_req, [short_req], processed_tokens=53248, chunk_budget=16384
                )
            )
            self.policy.reset_chunk_park(long_req)
            self.assertTrue(
                self.policy.should_park_chunked_req(
                    long_req, [short_req], processed_tokens=69632, chunk_budget=16384
                )
            )

    def test_two_chunk_short_req_parking_and_depth_guard(self):
        from sglang.srt.environ import envs

        long_req = self.make_req("long", 200000, cached=32768, arrived_tokens=0)
        two_chunk_req = self.make_req("two_chunk", 24576, arrived_tokens=32768)
        too_long_req = self.make_req("too_long", 40960, arrived_tokens=32768)
        short_req = self.make_req("short", 4096, arrived_tokens=32768)

        # Default MAX_CHUNKS=1 keeps 24k out even when threshold=32768.
        with envs.SGLANG_SPF_PARK_CHUNK_SHORT_THRESHOLD.override(32768):
            self.assertFalse(
                self.policy.should_park_chunked_req(
                    long_req,
                    [two_chunk_req],
                    processed_tokens=32768,
                    chunk_budget=16384,
                )
            )

        # MAX_CHUNKS=2 admits 16k-32k requests while still rejecting >32k and
        # refusing to nest parking when active_chunked_depth > 1.
        with (
            envs.SGLANG_SPF_PARK_CHUNK_SHORT_THRESHOLD.override(32768),
            envs.SGLANG_SPF_PARK_CHUNK_MAX_CHUNKS.override(2),
        ):
            self.assertTrue(
                self.policy.should_park_chunked_req(
                    long_req,
                    [two_chunk_req],
                    processed_tokens=32768,
                    chunk_budget=16384,
                    active_chunked_depth=1,
                )
            )
            self.assertFalse(
                self.policy.should_park_chunked_req(
                    long_req,
                    [too_long_req],
                    processed_tokens=32768,
                    chunk_budget=16384,
                    active_chunked_depth=1,
                )
            )
            self.assertFalse(
                self.policy.should_park_chunked_req(
                    long_req,
                    [short_req],
                    processed_tokens=32768,
                    chunk_budget=16384,
                    active_chunked_depth=2,
                )
            )

            # Candidate action caps work to rem_chunk_tokens + (max_chunks - 1) * budget
            # so a co-batched 2-chunk request never spills into a 3rd pass.
            self.assertEqual(
                self.policy.parked_chunk_candidate_action(
                    two_chunk_req,
                    long_req,
                    processed_tokens=32768,
                    chunk_budget=16384,
                    rem_chunk_tokens=16384,
                ),
                "admit",
            )
            self.assertEqual(
                self.policy.parked_chunk_candidate_action(
                    two_chunk_req,
                    long_req,
                    processed_tokens=32768,
                    chunk_budget=16384,
                    rem_chunk_tokens=12288,
                ),
                "admit",
            )
            near_32k_req = self.make_req("near_32k", 30720, arrived_tokens=32768)
            self.assertEqual(
                self.policy.parked_chunk_candidate_action(
                    near_32k_req,
                    long_req,
                    processed_tokens=32768,
                    chunk_budget=16384,
                    rem_chunk_tokens=12288,
                ),
                "skip",
            )
            self.assertEqual(
                self.policy.parked_chunk_candidate_action(
                    too_long_req,
                    long_req,
                    processed_tokens=32768,
                    chunk_budget=16384,
                    rem_chunk_tokens=16384,
                ),
                "skip",
            )


if __name__ == "__main__":
    unittest.main()
