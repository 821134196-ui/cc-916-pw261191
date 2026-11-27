"""Tests for the bounded-size inference cache scheduler."""

import unittest

from streamsched import RequestState, Scheduler
from streamsched.pages import OutOfPages


def tokens(n, base=100):
    return [base + i for i in range(n)]


class ReferenceRun:
    """Uninterrupted single-request run used as the correctness oracle."""

    @staticmethod
    def run(rid, prompt, steps, page_tokens=8, vocab=64):
        s = Scheduler(num_pages=256, page_tokens=page_tokens)
        s.submit(rid, prompt, steps)
        out = s.run(rid)
        assert s.requests[rid].state is RequestState.FINISHED
        return out


class SchedulerBasics(unittest.TestCase):
    def test_run_to_completion_and_cache_reclaim(self):
        s = Scheduler(num_pages=8, page_tokens=4, retain_cache=False)
        s.submit("a", tokens(5), 6)
        generated = s.run("a")
        self.assertEqual(len(generated), 6)
        self.assertEqual(s.requests["a"].state, RequestState.FINISHED)
        # With no retained cache every page is reclaimed the moment the
        # request finishes.
        self.assertEqual(s.pool.num_free, 8)
        s.check_invariants()

    def test_output_matches_reference(self):
        prompt = tokens(13)
        expected = ReferenceRun.run("a", prompt, 7)
        s = Scheduler(num_pages=64, page_tokens=4)
        s.submit("a", prompt, 7)
        s.run("a")
        self.assertEqual(s.requests["a"].stream(), expected)

    def test_model_history_uses_the_cache(self):
        s = Scheduler(num_pages=16, page_tokens=4)
        s.submit("a", [1, 2, 3], 3)
        out = s.run("a")
        expected = s.model.simulate_batch("a", [1, 2, 3], 0, 3)
        self.assertEqual(out, expected)

    def test_duplicate_ids_and_empty_prompt_rejected(self):
        s = Scheduler()
        s.submit("a", [1], 1)
        with self.assertRaises(Exception):
            s.submit("a", [1], 1)
        with self.assertRaises(Exception):
            s.submit("b", [], 1)
        with self.assertRaises(Exception):
            s.submit("c", [1], -1)

    def test_pool_exhaustion_surfaces(self):
        s = Scheduler(num_pages=2, page_tokens=2, retain_cache=False)
        s.submit("a", tokens(9), 4)
        with self.assertRaises(OutOfPages):
            s.run("a")


class PauseResume(unittest.TestCase):
    def test_paused_stream_does_not_advance_and_resumes_identically(self):
        prompt = tokens(10)
        expected = ReferenceRun.run("a", prompt, 6)

        s = Scheduler(num_pages=64, page_tokens=4)
        s.submit("a", prompt, 6)
        first = s.run("a", steps=2)
        s.pause("a")
        before = (s.requests["a"].table.tokens(), s.requests["a"].page_ids())
        self.assertIsNone(s.step("a"))  # paused: no token
        self.assertIsNone(s.step("a"))
        after = (s.requests["a"].table.tokens(), s.requests["a"].page_ids())
        self.assertEqual(before, after)
        self.assertEqual(s.requests["a"].state, RequestState.PAUSED)
        # Pages stay pinned while paused: the cache has not reclaimed them.
        self.assertGreater(s.pool.num_used, 0)

        s.resume("a")
        rest = s.run("a")
        self.assertEqual(first + rest, expected)
        s.check_invariants()

    def test_pause_pins_pages_until_finish(self):
        s = Scheduler(num_pages=16, page_tokens=4, retain_cache=False)
        s.submit("a", tokens(4), 2)
        s.run("a", steps=1)
        s.pause("a")
        used = s.pool.num_used
        self.assertEqual(used, 2)
        s.run("a")  # no-op while paused
        self.assertEqual(s.pool.num_used, used)
        s.resume("a")
        s.run("a")
        self.assertEqual(s.requests["a"].state, RequestState.FINISHED)
        self.assertEqual(s.pool.num_used, 0)

    def test_start_paused_and_pause_before_prefill(self):
        s = Scheduler(num_pages=16, page_tokens=4)
        s.submit("a", tokens(3), 2, start_paused=True)
        self.assertEqual(s.requests["a"].state, RequestState.PAUSED)
        self.assertEqual(s.pool.num_used, 0)
        self.assertIsNone(s.step("a"))
        s.resume("a")
        self.assertEqual(len(s.run("a")), 2)

    def test_illegal_transitions(self):
        s = Scheduler()
        s.submit("a", [1, 2], 1)
        s.run("a")
        with self.assertRaises(Exception):
            s.pause("a")
        with self.assertRaises(Exception):
            s.resume("a")
        with self.assertRaises(Exception):  # cannot cancel a finished request
            s.cancel("a")


class PrefixSharing(unittest.TestCase):
    prompt = tokens(17)

    def test_second_request_reuses_pages_of_first(self):
        s = Scheduler(num_pages=32, page_tokens=4)
        s.submit("a", self.prompt, 0)
        s.run("a")
        first_pages = s.requests["a"].pages_at_end
        self.assertEqual(len(first_pages), 5)  # 17 / 4 rounded up
        # The full prefix pages are stored in the cache.
        self.assertGreaterEqual(s.cache.num_blocks(), 4)

        s.submit("b", self.prompt, 0)
        s.run("b")
        second_pages = s.requests["b"].pages_at_end
        self.assertEqual(
            first_pages[:4],
            second_pages[:4],
            "full prefix pages must be shared between identical prompts",
        )
        self.assertEqual(s.requests["b"].table.tokens(), [])
        s.check_invariants()

    def test_shared_prefix_is_not_duplicated(self):
        s = Scheduler(num_pages=32, page_tokens=4, retain_cache=True)
        baseline = Scheduler(num_pages=32, page_tokens=4, retain_cache=True)
        s.submit("a", self.prompt, 0)
        s.run("a")
        used_after_first = s.pool.num_used
        s.submit("b", self.prompt, 0)
        s.run("b")
        self.assertEqual(
            s.pool.num_used,
            used_after_first,
            "a shared prompt must not allocate new permanent pages",
        )
        self.assertGreater(s.cache.hits, 0)
        # Sanity: a private scheduler with the same single prompt uses the
        # same number of pages as the shared one.
        baseline.submit("a", self.prompt, 0)
        baseline.run("a")
        self.assertEqual(baseline.pool.num_used, used_after_first)
        s.check_invariants()

    def test_hit_length_is_page_aligned_and_reads_correctly(self):
        s = Scheduler(num_pages=32, page_tokens=4)
        s.submit("a", self.prompt, 0)
        s.run("a")
        hit = s.cache.lookup(self.prompt)
        self.assertEqual(hit.length, 17)  # includes the partial tail page
        self.assertEqual(
            [t for p in hit.pages for t in p.contents()], self.prompt
        )
        # A partial match stops at the first differing page.
        other = self.prompt[:9] + [999]
        self.assertEqual(s.cache.lookup(other).length, 8)

    def test_diverging_prompt_does_not_corrupt_cached_prefix(self):
        s = Scheduler(num_pages=64, page_tokens=4)
        s.submit("a", self.prompt, 0)
        s.run("a")
        snapshot = tuple(s.cache.lookup(self.prompt).pages[0].contents())

        divergent = self.prompt[:10] + [7, 7, 7]
        s.submit("b", divergent, 3)
        s.run("b")
        # The cached block for page 0 is byte-for-byte unchanged.
        self.assertEqual(s.cache.lookup(self.prompt).pages[0].contents(), snapshot)
        s.check_invariants()

    def test_concurrent_requests_share_blocks_in_flight(self):
        s = Scheduler(num_pages=64, page_tokens=4)
        s.submit("a", tokens(12), 8)
        s.submit("b", tokens(12), 8)
        out = s.run_all()
        self.assertNotEqual(out["a"], out["b"])
        # Both streams match independent runs: sharing changed nothing about
        # the model state each request sees.
        self.assertEqual(out["a"], ReferenceRun.run("a", tokens(12), 8, page_tokens=4))
        self.assertEqual(out["b"], ReferenceRun.run("b", tokens(12), 8, page_tokens=4))
        # The second request adopted the first request's full pages.
        self.assertGreater(s.cache.hits, 0)
        a_pages = s.requests["a"].pages_at_end
        b_pages = s.requests["b"].pages_at_end
        self.assertEqual(a_pages[:3], b_pages[:3])
        s.check_invariants()


class ForkCopyOnWrite(unittest.TestCase):
    def make_shared_tail(self):
        """Return (scheduler, parent) whose tail page is half full and shared."""
        s = Scheduler(num_pages=32, page_tokens=4, retain_cache=False)
        prompt = tokens(6)  # 1 full page + tail page with 2 tokens
        s.submit("a", prompt, 10)
        s.run("a", steps=1)  # tail now has 3 tokens
        self.assertFalse(s.requests["a"].table.needs_cow())
        child = s.fork("a", "b", 6)
        self.assertTrue(s.requests["a"].table.needs_cow())
        self.assertEqual(s.requests["a"].page_ids(), child.page_ids())
        return s

    def test_fork_shares_pages_until_writes(self):
        s = self.make_shared_tail()
        a, b = s.requests["a"], s.requests["b"]
        shared_pids = a.page_ids()
        self.assertEqual(b.page_ids(), shared_pids)
        self.assertEqual([s.pool.refcount(p) for p in shared_pids], [2, 2])

        a_out = s.run("a", steps=2)
        b_out = s.run("b", steps=2)
        # Exactly one copy: the first writer gets a private tail page, which
        # drops the shared page's reference count back to one for the other
        # writer, who can then append in place.
        self.assertEqual(s.pool.total_copies, 1)
        self.assertNotEqual(a.page_ids(), b.page_ids())
        self.assertNotIn(a.page_ids()[-1], b.page_ids())
        self.assertNotEqual(a_out, b_out)

        # Each stream matches an independent run from its own fork context.
        fork_ctx = tokens(6) + [a.stream()[0]]
        self.assertEqual(
            a_out, s.model.simulate_batch("a", fork_ctx, 1, 2)
        )
        # The child restarts its own generation count at step 0.
        self.assertEqual(
            b_out, s.model.simulate_batch("b", fork_ctx, 0, 2)
        )

    def test_child_and_parent_do_not_mix_outputs(self):
        s = self.make_shared_tail()
        parent_ctx = s.requests["a"].table.tokens()
        child_ctx = s.requests["b"].table.tokens()
        out = s.run_all(max_rounds=3)
        self.assertEqual(parent_ctx, child_ctx)
        self.assertFalse(s.requests["a"].state.terminal)
        self.assertFalse(s.requests["b"].state.terminal)
        # Each table's contents are exactly its own context plus its own
        # generated tokens: no output has leaked across the fork.
        self.assertEqual(s.requests["b"].table.tokens(),
                         child_ctx + s.requests["b"].generated)
        self.assertEqual(
            s.requests["a"].table.tokens(),
            tokens(6) + s.requests["a"].stream(),
        )
        self.assertEqual(
            s.requests["b"].table.tokens(),
            child_ctx + s.requests["b"].stream(),
        )
        self.assertNotEqual(s.requests["a"].stream()[1:], s.requests["b"].stream()[1:])
        # ``out`` counts only tokens produced by this run_all call; the
        # parent had already generated one token before the fork.
        self.assertEqual(out["a"], s.requests["a"].generated[1:])
        self.assertEqual(out["b"], s.requests["b"].generated)
        s.check_invariants()

    def test_forked_child_declared_context_matches_parent(self):
        s = self.make_shared_tail()
        self.assertEqual(
            s.requests["b"].initial_tokens, tuple(s.requests["a"].table.tokens())
        )
        self.assertTrue(s.requests["b"].prefilled)

    def test_fork_rejects_terminal_parent(self):
        s = Scheduler()
        s.submit("a", [1, 2, 3], 1)
        s.run("a")
        with self.assertRaises(Exception):
            s.fork("a", "b", 1)

    def test_fork_before_prefill_loads_parent_context(self):
        prompt = tokens(5)
        s = Scheduler(num_pages=16, page_tokens=4, retain_cache=False)
        parent = s.submit("a", prompt, 4)
        # The parent is still queued and has computed nothing yet.
        self.assertFalse(parent.prefilled)
        child = s.fork("a", "b", 3)
        self.assertTrue(parent.prefilled)
        self.assertEqual(child.table.tokens(), prompt)
        self.assertEqual(child.page_ids(), parent.page_ids())
        # The parent stays queued; the fork must not start it running.
        self.assertEqual(parent.state, RequestState.QUEUED)
        s.run_all()
        self.assertEqual(parent.stream(), ReferenceRun.run("a", prompt, 4, page_tokens=4))
        self.assertEqual(len(child.stream()), 3)
        s.check_invariants()

    def test_fork_paused_unprefilled_parent_stays_paused(self):
        s = Scheduler(num_pages=16, page_tokens=4)
        s.submit("a", tokens(4), 2, start_paused=True)
        s.fork("a", "b", 2)
        self.assertEqual(s.requests["a"].state, RequestState.PAUSED)
        self.assertEqual(len(s.run("b")), 2)
        self.assertEqual(s.requests["a"].stream(), [])
        s.check_invariants()


class Cancellation(unittest.TestCase):
    def test_cancel_releases_only_own_references(self):
        s = Scheduler(num_pages=32, page_tokens=4, retain_cache=False)
        prompt = tokens(6)
        s.submit("a", prompt, 10)
        s.run("a", steps=2)
        b = s.fork("a", "b", 10)
        shared = s.requests["a"].page_ids()
        self.assertEqual(shared, b.page_ids())

        s.cancel("b")
        self.assertEqual(s.requests["b"].state, RequestState.CANCELLED)
        self.assertEqual(b.page_ids(), [])
        # Every shared page lost exactly one reference and survived for a.
        self.assertEqual([s.pool.refcount(p) for p in shared], [1, 1])
        self.assertEqual(s.requests["a"].page_ids(), shared)
        s.check_invariants()

        # a can continue and still produce a correct stream.
        s.run("a")
        self.assertEqual(
            s.requests["a"].stream(),
            ReferenceRun.run("a", prompt, 10, page_tokens=4),
        )

    def test_cancel_reclaims_private_pages_immediately(self):
        s = Scheduler(num_pages=16, page_tokens=4, retain_cache=False)
        s.submit("a", tokens(9), 5)  # 3 private pages
        s.run("a", steps=1)
        self.assertEqual(s.pool.num_used, 3)
        s.cancel("a")
        self.assertEqual(s.pool.num_used, 0)
        self.assertEqual(s.requests["a"].state, RequestState.CANCELLED)
        s.check_invariants()

    def test_cancel_while_paused_then_resume_is_refused(self):
        s = Scheduler()
        s.submit("a", tokens(4), 4)
        s.run("a", steps=1)
        s.pause("a")
        s.cancel("a")
        with self.assertRaises(Exception):
            s.resume("a")
        self.assertIsNone(s.step("a"))

    def test_cancel_does_not_affect_cached_prefix(self):
        s = Scheduler(num_pages=32, page_tokens=4, retain_cache=True)
        prompt = tokens(9)
        s.submit("a", prompt, 0)
        s.run("a")
        blocks = s.cache.num_blocks()
        s.submit("b", prompt, 0)
        s.run("b", steps=0)
        # b has adopted shared pages; cancelling b must not drop them.
        s.cancel("b")
        self.assertEqual(s.cache.num_blocks(), blocks)
        self.assertEqual(s.cache.lookup(prompt).length, 9)
        s.check_invariants()

    def test_cancel_twice_is_idempotent(self):
        s = Scheduler()
        s.submit("a", [1, 2, 3], 3)
        s.run("a", steps=1)
        s.cancel("a")
        used = s.pool.num_used
        s.cancel("a")
        self.assertEqual(s.pool.num_used, used)

    def test_cancel_after_fork_with_shared_partial_tail(self):
        s = Scheduler(num_pages=32, page_tokens=4, retain_cache=False)
        s.submit("a", tokens(6), 10)
        s.run("a", steps=1)
        s.fork("a", "b", 10)
        s.cancel("a")
        # b's state is untouched even though a was cancelled first.
        self.assertEqual(s.requests["b"].table.tokens(), tokens(6) + s.requests["a"].stream())
        out = s.run("b")
        self.assertEqual(len(out), 10)
        s.check_invariants()


class CacheReclamation(unittest.TestCase):
    def test_clear_cache_reclaims_everything(self):
        s = Scheduler(num_pages=32, page_tokens=4)
        s.submit("a", tokens(13), 0)
        s.run("a")
        self.assertEqual(s.requests["a"].state, RequestState.FINISHED)
        self.assertGreater(s.pool.num_used, 0)
        reclaimed = s.clear_cache()
        self.assertEqual(reclaimed, 4)  # ceil(13/4)
        self.assertEqual(s.pool.num_free, 32)
        s.check_invariants()

    def test_finished_pages_pinned_only_by_cache(self):
        s = Scheduler(num_pages=32, page_tokens=4, retain_cache=False)
        s.submit("a", tokens(13), 2)
        s.run("a")
        self.assertEqual(s.pool.num_used, 0)
        s2 = Scheduler(num_pages=32, page_tokens=4, retain_cache=True)
        s2.submit("a", tokens(13), 2)
        s2.run("a")
        self.assertEqual(s2.pool.num_used, 4)

    def test_no_leak_after_mixed_workload(self):
        s = Scheduler(num_pages=64, page_tokens=4, retain_cache=False)
        base = tokens(10)
        s.submit("a", base, 12)
        s.submit("b", base[:7] + [55], 5)
        s.run("a", steps=3)
        s.fork("a", "c", 4)
        s.submit("d", tokens(6, base=200), 2)
        s.run_all(max_rounds=2)
        s.cancel("b")
        s.run_all()
        s.check_invariants()
        for req in s.requests.values():
            self.assertIn(
                req.state, (RequestState.FINISHED, RequestState.CANCELLED)
            )
        self.assertEqual(s.pool.num_used, 0)

    def test_eviction_keeps_live_requests_intact(self):
        # A tight pool containing only cache entries must evict, not fail.
        s = Scheduler(num_pages=6, page_tokens=4)
        s.submit("a", tokens(12), 0)
        s.run("a")
        self.assertEqual(s.pool.num_used, 3)  # all pinned by the cache
        s.submit("b", tokens(20, base=500), 4)
        out = s.run("b")  # needs 6 pages; evicts a's cached blocks
        self.assertEqual(
            out, ReferenceRun.run("b", tokens(20, base=500), 4, page_tokens=4)
        )
        self.assertEqual(s.requests["b"].state, RequestState.FINISHED)
        s.check_invariants()

    def test_eviction_drops_only_cache_references(self):
        s = Scheduler(num_pages=6, page_tokens=4)
        # a is paused and owns 3 pages; the cache owns nothing else.
        s.submit("a", tokens(9), 10)
        s.run("a", steps=1)
        s.pause("a")
        pinned = s.requests["a"].page_ids()
        self.assertEqual(s.pool.num_free, 3)
        s.submit("b", tokens(24, base=700), 1)
        # Needs more than 3 free pages: with nothing evictable this must fail
        # rather than take a's pages.
        with self.assertRaises(OutOfPages):
            s.run("b")
        self.assertEqual(s.requests["a"].page_ids(), pinned)
        self.assertFalse(s.requests["b"].state.terminal)
        self.assertEqual([s.pool.refcount(p) for p in pinned], [1, 1, 1])
        s.check_invariants()
        # Drop the failed request's partially allocated pages, then resume a.
        s.cancel("b")
        s.resume("a")
        s.run("a")
        self.assertEqual(
            s.requests["a"].stream(),
            ReferenceRun.run("a", tokens(9), 10, page_tokens=4),
        )


class Invariants(unittest.TestCase):
    def test_check_invariants_catches_refcount_drift(self):
        s = Scheduler(num_pages=16, page_tokens=4)
        s.submit("a", tokens(5), 4)
        s.run("a", steps=1)
        # Corrupt accounting the way a rogue release would.
        s.pool.addref(s.pool.page(s.requests["a"].page_ids()[0]))
        with self.assertRaises(AssertionError):
            s.check_invariants()

    def test_shared_page_mutation_is_detected(self):
        s = Scheduler(num_pages=16, page_tokens=4)
        s.submit("a", tokens(5), 4)
        s.run("a", steps=1)
        pid = s.requests["a"].page_ids()[0]
        page = s.pool.page(pid)
        page.tokens[0] = 12345  # simulate an escaped writer
        with self.assertRaises(AssertionError):
            s.check_invariants()

    def test_stats_reflect_state(self):
        s = Scheduler(num_pages=8, page_tokens=4)
        s.submit("a", tokens(4), 2)
        s.run("a", steps=1)
        st = s.stats()
        self.assertEqual(st.capacity, 8)
        # One page for the 4-token prompt, one for the generated token.
        self.assertEqual(st.used_pages, 2)
        self.assertEqual(st.live_requests, 1)
        self.assertEqual(st.states, {"running": 1})


if __name__ == "__main__":
    unittest.main()
