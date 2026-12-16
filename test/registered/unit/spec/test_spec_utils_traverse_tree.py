"""Regression test for spec_utils.traverse_tree calling xgrammar with tensors.

xgrammar 0.2.0 tightened its FFI binding and rejects 0-d tensors where Python
ints are expected. The dfs in traverse_tree recurses with `retrieve_next_token[curr]`
and reads `draft_tokens[curr]`, both of which return 0-d tensors and must be
explicitly cast before being handed to the grammar matcher.
"""

import gc
import sys
import unittest
import weakref
from unittest.mock import MagicMock

import pytest
import torch

from sglang.srt.speculative.spec_utils import GrammarTree, traverse_tree
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestTraverseTreePassesIntsToGrammar(unittest.TestCase):
    def _record_grammar(self):
        """A grammar mock that records every call argument and rejects torch tensors."""
        grammar = MagicMock()
        grammar.is_terminated.return_value = False
        accept_calls = []
        fill_calls = []

        def record_accept(token):
            if isinstance(token, torch.Tensor):
                raise TypeError(f"accept_token got torch.Tensor: {token!r}")
            accept_calls.append(token)

        def record_fill(bitmask, idx):
            if isinstance(idx, torch.Tensor):
                raise TypeError(f"fill_vocab_mask got torch.Tensor idx: {idx!r}")
            fill_calls.append(idx)

        grammar.accept_token.side_effect = record_accept
        grammar.fill_vocab_mask.side_effect = record_fill
        grammar.rollback.return_value = None
        return grammar, accept_calls, fill_calls

    def _chain(self, verify_ids_2d):
        """Row 0 of the links chain-verify algorithms actually feed traverse_tree."""
        links = GrammarTree.from_linear_chain(verify_ids_2d).resolve()
        return tuple(t[0] for t in links)

    def test_branching_tree_passes_ints(self):
        # Binary tree exercises both child recursion and sibling recursion:
        #   0 ─┬─ 1
        #      └─ 2 ─── 3
        retrieve_next_token = torch.tensor([1, -1, 3, -1], dtype=torch.int32)
        retrieve_next_sibling = torch.tensor([-1, 2, -1, -1], dtype=torch.int32)
        draft_tokens = torch.tensor([100, 11, 22, 33], dtype=torch.int64)
        # all bits set: every draft token passes the parent's bitmask check
        bitmask = torch.full((4, 4), -1, dtype=torch.int32)

        grammar, accept_calls, fill_calls = self._record_grammar()
        traverse_tree(
            retrieve_next_token,
            retrieve_next_sibling,
            draft_tokens,
            grammar,
            bitmask,
        )

        self.assertEqual(set(accept_calls), {11, 22, 33})
        self.assertEqual(set(fill_calls), {0, 1, 2, 3})
        for token in accept_calls:
            self.assertIsInstance(token, int)
        for idx in fill_calls:
            self.assertIsInstance(idx, int)

    def test_linear_chain_visits_all_positions_in_order(self):
        # Chain-verify algorithms (DFLASH/DSPARK) have no branching, so their tree
        # degenerates to 0 -- 1 -- 2 -- 3 with column 0 the already-committed token.
        rnt, rns, draft_tokens = self._chain(torch.tensor([[100, 11, 22, 33]]))
        self.assertEqual(rnt.tolist(), [1, 2, 3, -1])
        self.assertEqual(rns.tolist(), [-1, -1, -1, -1])
        bitmask = torch.full((4, 4), -1, dtype=torch.int32)  # all allowed

        grammar, accept_calls, fill_calls = self._record_grammar()
        traverse_tree(rnt, rns, draft_tokens, grammar, bitmask)

        # Root (col 0) is never accepted; every draft token is, in chain order.
        self.assertEqual(accept_calls, [11, 22, 33])
        self.assertEqual(fill_calls, [0, 1, 2, 3])
        for token in accept_calls:
            self.assertIsInstance(token, int)
        for idx in fill_calls:
            self.assertIsInstance(idx, int)

    def test_linear_chain_stops_at_grammar_reject(self):
        # A draft token the grammar disallows must stop the descent: no accept/fill
        # for that node or anything after it, so the mask rows past it stay unfilled
        # and only the already-filled prefix can be committed.
        rnt, rns, draft_tokens = self._chain(torch.tensor([[100, 5, 7, 9]]))
        bitmask = torch.full((4, 4), -1, dtype=torch.int32)  # all allowed
        # Disallow token id 7 (draft_tokens[2]) in node 1's mask (its parent).
        bitmask[1, 7 // 32] &= ~(1 << (7 % 32))

        grammar, accept_calls, fill_calls = self._record_grammar()
        traverse_tree(rnt, rns, draft_tokens, grammar, bitmask)

        # Node 1 accepted+filled; node 2 rejected -> node 2 and node 3 skipped.
        self.assertEqual(accept_calls, [5])
        self.assertEqual(fill_calls, [0, 1])

    def _rejecting_grammar(self, poison_token):
        """Grammar mock whose matcher rejects one token the parent mask allowed.

        Mirrors XGrammarGrammar.accept_token raising `ValueError: Tokens not
        accepted` when the matcher disagrees with a draft token that still passed
        the parent bitmask row (a mask/matcher desync).
        """
        grammar = MagicMock()
        grammar.is_terminated.return_value = False
        accept_calls = []
        fill_calls = []

        def record_accept(token):
            accept_calls.append(token)
            if token == poison_token:
                raise ValueError(f"Tokens not accepted: {token}")

        grammar.accept_token.side_effect = record_accept
        grammar.fill_vocab_mask.side_effect = lambda _bitmask, idx: fill_calls.append(
            idx
        )
        grammar.rollback.return_value = None
        return grammar, accept_calls, fill_calls

    def test_grammar_reject_prunes_branch_without_raising(self):
        # A draft token that passed the parent mask row can still be rejected by
        # the matcher. That ValueError used to escape traverse_tree and kill the
        # scheduler; instead it must clear the token in the parent row, prune that
        # branch, and keep verifying sibling branches. Tree: root 0 -> child 1,
        # with 1's sibling 2 (both children of the root).
        retrieve_next_token = torch.tensor([1, -1, -1], dtype=torch.int32)
        retrieve_next_sibling = torch.tensor([-1, 2, -1], dtype=torch.int32)
        draft_tokens = torch.tensor([100, 11, 22], dtype=torch.int64)
        bitmask = torch.full((3, 4), -1, dtype=torch.int32)  # all allowed

        grammar, accept_calls, fill_calls = self._rejecting_grammar(poison_token=11)
        traverse_tree(
            retrieve_next_token,
            retrieve_next_sibling,
            draft_tokens,
            grammar,
            bitmask,
        )

        # Node 1 (11) is attempted and rejected -> pruned, not filled; its sibling
        # node 2 (22) is still accepted and filled.
        self.assertEqual(accept_calls, [11, 22])
        self.assertEqual(fill_calls, [0, 2])
        # The rejected token is cleared from its parent (root) mask row, so verify
        # will not accept it.
        self.assertEqual(int(bitmask[0, 11 // 32] & (1 << (11 % 32))), 0)


class _PathGrammar:
    def __init__(self, rejected_token=None):
        self.path = [40]
        self.rejected_token = rejected_token
        self.accept_attempts = []
        self.fill_paths = {}
        self.rollback_count = 0

    def accept_token(self, token):
        self.accept_attempts.append(token)
        if token == self.rejected_token:
            raise ValueError("token rejected")
        self.path.append(token)

    def rollback(self, count):
        assert len(self.path) > count
        del self.path[-count:]
        self.rollback_count += count

    def is_terminated(self):
        return False

    def fill_vocab_mask(self, mask, idx):
        self.fill_paths[idx] = tuple(self.path)
        mask[idx].fill_(-1)
        mask[idx, 0] &= ~(1 << len(self.path))


@pytest.mark.parametrize(
    "next_token,next_sibling,expected_paths",
    [
        (
            [1, 2, 3, -1],
            [-1, -1, -1, -1],
            {0: (40,), 1: (40, 31), 2: (40, 31, 32), 3: (40, 31, 32, 63)},
        ),
        (
            [1, -1, 3, -1],
            [-1, 2, -1, -1],
            {0: (40,), 1: (40, 31), 2: (40, 32), 3: (40, 32, 63)},
        ),
    ],
)
def test_tree_masks_follow_path_and_restore_state(
    next_token, next_sibling, expected_paths
):
    grammar = _PathGrammar()
    mask = torch.zeros((4, 2), dtype=torch.int32)
    traverse_tree(
        torch.tensor(next_token),
        torch.tensor(next_sibling),
        torch.tensor([40, 31, 32, 63]),
        grammar,
        mask,
        vocab_size=64,
    )
    expected = torch.tensor(
        [[-1 - (1 << len(expected_paths[i])), -1] for i in range(4)], dtype=torch.int32
    )
    assert torch.equal(mask, expected)
    assert grammar.fill_paths == expected_paths
    assert grammar.path == [40]
    assert grammar.rollback_count == 3


def test_rejection_and_vocab_bounds_prune_without_extra_rollback():
    grammar = _PathGrammar(rejected_token=31)
    mask = torch.full((6, 2), 17, dtype=torch.int32)
    traverse_tree(
        torch.tensor([1, 2, -1, -1, -1, -1]),
        torch.tensor([-1, 3, -1, 4, 5, -1]),
        torch.tensor([40, 31, 8, 31, 64, 63]),
        grammar,
        mask,
        vocab_size=64,
    )
    expected = torch.full_like(mask, 17)
    expected[0] = torch.tensor([2147483645, -1])
    expected[5] = torch.tensor([-5, -1])
    assert torch.equal(mask, expected)
    assert grammar.fill_paths == {0: (40,), 5: (40, 63)}
    assert grammar.accept_attempts == [31, 63]
    assert grammar.path == [40]
    assert grammar.rollback_count == 1


class _RecordingGrammar:
    def __init__(self, fail_fill_idx=None, clear_bit=None, fail_rollback_token=None):
        self.events = []
        self.active_tokens = []
        self.fail_fill_idx = fail_fill_idx
        self.clear_bit = clear_bit
        self.fail_rollback_token = fail_rollback_token

    def accept_token(self, token):
        self.events.append(("accept", token))
        self.active_tokens.append(token)

    def rollback(self, k):
        if k != 1:
            raise AssertionError(f"unexpected rollback count: {k}")
        token = self.active_tokens.pop()
        self.events.append(("rollback", token))
        if token == self.fail_rollback_token:
            raise RuntimeError(f"rollback failure at {token}")

    def is_terminated(self):
        return False

    def fill_vocab_mask(self, mask, idx):
        self.events.append(("fill", idx))
        if idx == self.fail_fill_idx:
            raise RuntimeError(f"mask failure at {idx}")
        if self.clear_bit is not None and idx == self.clear_bit[0]:
            token = self.clear_bit[1]
            mask[idx, token // 32] &= ~(1 << (token % 32))
        mask[idx, -1] = 100 + idx


def _branching_tree():
    # Node 1 and node 4 are root children. Node 2 and node 3 are node 1's
    # children; node 5 is node 4's child. Draft tokens stay below vocab_size=96.
    next_token = torch.tensor([1, 2, -1, -1, 5, -1])
    next_sibling = torch.tensor([-1, 4, 3, -1, -1, -1])
    draft_tokens = torch.tensor([0, 10, 20, 30, 40, 50])
    mask = torch.full((6, 3), -1, dtype=torch.int32)
    return next_token, next_sibling, draft_tokens, mask


def _traverse_branching_tree(grammar):
    next_token, next_sibling, draft_tokens, mask = _branching_tree()
    traverse_tree(
        next_token,
        next_sibling,
        draft_tokens,
        grammar,
        mask,
        vocab_size=96,
    )
    return mask


class TestTraverseTreeOrderAndCleanup(unittest.TestCase):
    def test_dfs_order_and_bitmask_writes_are_preserved(self):
        grammar = _RecordingGrammar()
        mask = _traverse_branching_tree(grammar)
        self.assertEqual(
            grammar.events,
            [
                ("fill", 0),
                ("accept", 10),
                ("fill", 1),
                ("accept", 20),
                ("fill", 2),
                ("rollback", 20),
                ("accept", 30),
                ("fill", 3),
                ("rollback", 30),
                ("rollback", 10),
                ("accept", 40),
                ("fill", 4),
                ("accept", 50),
                ("fill", 5),
                ("rollback", 50),
                ("rollback", 40),
            ],
        )
        self.assertEqual(grammar.active_tokens, [])
        self.assertTrue(bool((mask[:, :2] == -1).all()))
        self.assertEqual(mask[:, -1].tolist(), [100, 101, 102, 103, 104, 105])

    def test_dynamically_masked_out_draft_is_skipped(self):
        grammar = _RecordingGrammar(clear_bit=(1, 30))
        mask = _traverse_branching_tree(grammar)
        self.assertEqual(
            [event for event in grammar.events if event[0] == "accept"],
            [("accept", 10), ("accept", 20), ("accept", 40), ("accept", 50)],
        )
        self.assertEqual(
            [event for event in grammar.events if event[0] == "fill"],
            [("fill", 0), ("fill", 1), ("fill", 2), ("fill", 4), ("fill", 5)],
        )
        self.assertEqual(
            [event for event in grammar.events if event[0] == "rollback"],
            [("rollback", 20), ("rollback", 10), ("rollback", 50), ("rollback", 40)],
        )
        self.assertEqual(grammar.active_tokens, [])
        self.assertEqual(int(mask[1, 0] & (1 << 30)), 0)

    def test_exception_rolls_back_every_accepted_ancestor(self):
        grammar = _RecordingGrammar(fail_fill_idx=2)
        with self.assertRaisesRegex(RuntimeError, "mask failure at 2"):
            _traverse_branching_tree(grammar)
        self.assertEqual(
            grammar.events,
            [
                ("fill", 0),
                ("accept", 10),
                ("fill", 1),
                ("accept", 20),
                ("fill", 2),
                ("rollback", 20),
                ("rollback", 10),
            ],
        )
        self.assertEqual(grammar.active_tokens, [])

    def test_rollback_failure_does_not_mask_traversal_exception(self):
        grammar = _RecordingGrammar(fail_fill_idx=2, fail_rollback_token=20)
        with self.assertLogs("sglang.srt.speculative.spec_utils", level="ERROR") as logs:
            with self.assertRaisesRegex(RuntimeError, "mask failure at 2"):
                _traverse_branching_tree(grammar)
        self.assertIn(
            "Grammar rollback failed during exception cleanup", logs.output[0]
        )
        self.assertEqual(
            [event for event in grammar.events if event[0] == "rollback"],
            [("rollback", 20), ("rollback", 10)],
        )
        self.assertEqual(grammar.active_tokens, [])

    def test_traversal_releases_grammar_without_cyclic_gc(self):
        was_enabled = gc.isenabled()
        gc.disable()
        try:
            grammar = _RecordingGrammar()
            grammar_ref = weakref.ref(grammar)
            _traverse_branching_tree(grammar)
            del grammar
            self.assertIsNone(grammar_ref())

            grammar = _RecordingGrammar(fail_fill_idx=2)
            grammar_ref = weakref.ref(grammar)
            try:
                _traverse_branching_tree(grammar)
            except RuntimeError as exc:
                self.assertEqual(str(exc), "mask failure at 2")
            else:
                self.fail("expected mask failure")
            del grammar
            self.assertIsNone(grammar_ref())
        finally:
            if was_enabled:
                gc.enable()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
