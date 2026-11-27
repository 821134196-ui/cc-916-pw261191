"""Randomised end-to-end tests: invariants hold after every operation.

Two properties are checked against an independent oracle:

* **No cross-talk.** For every request, the tokens it generated equal what a
  lone simulation would produce from that request's own context, regardless of
  sharing, forks, pauses, or cancellations happening around it.
* **Accounting.** After every single operation the pool, every live page
  table, and the prefix cache agree on reference counts, and no shared page
  has ever changed contents.
"""

import random
import unittest

from streamsched import RequestState, Scheduler
from streamsched.pages import OutOfPages

PROMPTS = [
    [1, 2, 3, 4, 5, 6, 7, 8, 9],
    [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
    [1, 2, 3, 4, 5, 99, 7, 8, 9],
    [20, 21, 22],
    [1, 2, 3, 4],
    list(range(30, 45)),
]


class RandomStress(unittest.TestCase):
    def test_random_workload_preserves_invariants_and_outputs(self):
        for seed in range(25):
            with self.subTest(seed=seed):
                self._one_run(random.Random(seed))

    def _one_run(self, rng):
        page_tokens = rng.choice([2, 3, 4, 5])
        pool_pages = rng.choice([6, 8, 12, 20])
        retain = rng.random() < 0.5
        s = Scheduler(
            num_pages=pool_pages, page_tokens=page_tokens, retain_cache=retain
        )
        next_id = 0
        inflight = []  # rids we may still step

        def submit():
            nonlocal next_id
            rid = f"r{next_id}"
            next_id += 1
            prompt = list(rng.choice(PROMPTS))
            # Occasional unique prompt to exercise full misses.
            if rng.random() < 0.3:
                prompt = prompt + [rng.randrange(64) for _ in range(rng.randrange(1, 8))]
            s.submit(rid, prompt, rng.randrange(1, 10))
            inflight.append(rid)

        def fork():
            nonlocal next_id
            live = [
                r for r in inflight
                if s.requests[r].state in (RequestState.RUNNING, RequestState.QUEUED)
            ]
            if not live or next_id >= 40:
                return
            parent = rng.choice(live)
            if s.requests[parent].state is RequestState.QUEUED:
                s.run(parent, steps=0)  # prefill so there is a context to fork
                if s.requests[parent].state is RequestState.QUEUED:
                    return
            rid = f"r{next_id}"
            next_id += 1
            try:
                s.fork(parent, rid, rng.randrange(1, 8))
            except Exception:
                return
            inflight.append(rid)

        for _ in range(rng.randrange(8, 26)):
            action = rng.choices(
                ["submit", "step", "run", "pause", "resume", "cancel", "fork",
                 "clear", "run_all"],
                weights=[3, 8, 5, 2, 2, 2, 2, 1, 3],
            )[0]
            try:
                if action == "submit":
                    submit()
                elif action == "fork":
                    fork()
                elif action == "step" and inflight:
                    s.step(rng.choice(inflight))
                elif action == "run" and inflight:
                    s.run(rng.choice(inflight), steps=rng.randrange(0, 5))
                elif action == "pause" and inflight:
                    rid = rng.choice(inflight)
                    if not s.requests[rid].state.terminal:
                        s.pause(rid)
                elif action == "resume" and inflight:
                    rid = rng.choice(inflight)
                    if s.requests[rid].state is RequestState.PAUSED:
                        s.resume(rid)
                elif action == "cancel" and inflight:
                    rid = rng.choice(inflight)
                    if not s.requests[rid].state.terminal:
                        s.cancel(rid)
                elif action == "clear":
                    s.clear_cache()
                elif action == "run_all":
                    s.run_all(max_rounds=rng.randrange(1, 4))
            except Exception as exc:  # only capacity errors are legitimate
                self.assertIsInstance(
                    exc, OutOfPages, f"unexpected {type(exc).__name__}: {exc}"
                )
            s.check_invariants()

        # Let everything runnable finish, then verify the oracle.  A tiny pool
        # may genuinely not fit every request at once; cancel the rest in that
        # case rather than treating it as a failure.
        for rid in list(inflight):
            if not s.requests[rid].state.terminal:
                if s.requests[rid].state is RequestState.PAUSED:
                    s.resume(rid)
        try:
            s.run_all()
        except OutOfPages:
            for rid in list(inflight):
                if not s.requests[rid].state.terminal:
                    s.cancel(rid)
            s.run_all()
        s.check_invariants()

        for rid, req in s.requests.items():
            if req.state is not RequestState.FINISHED:
                self.assertIn(req.state, (RequestState.CANCELLED, RequestState.PAUSED))
                continue
            expected = s.model.simulate_batch(
                req.rid, list(req.initial_tokens), 0, req.max_new_tokens
            )
            self.assertEqual(
                req.generated,
                expected,
                f"request {rid} was cross-contaminated (seed output poisoned)",
            )

        # With the cache cleared, only live requests may hold pages, and all
        # of these requests are terminal by now.
        s.clear_cache()
        s.check_invariants()
        self.assertEqual(s.pool.num_used, 0)


class Determinism(unittest.TestCase):
    def test_same_seed_same_result(self):
        def run_once():
            s = Scheduler(num_pages=16, page_tokens=3)
            s.submit("a", [1, 2, 3, 4, 5], 6)
            s.submit("b", [1, 2, 3, 9], 4)
            return s.run_all()

        self.assertEqual(run_once(), run_once())

    def test_stepwise_equals_batched(self):
        s = Scheduler(num_pages=32, page_tokens=4)
        s.submit("a", list(range(9)), 5)
        s.submit("b", list(range(9)), 5)
        batched = s.run_all()
        s2 = Scheduler(num_pages=32, page_tokens=4)
        s2.submit("a", list(range(9)), 5)
        s2.submit("b", list(range(9)), 5)
        stepwise = {"a": [], "b": []}
        while True:
            moved = False
            for rid in ("a", "b"):
                tok = s2.step(rid)
                if tok is not None:
                    stepwise[rid].append(tok)
                    moved = True
            if not moved:
                break
        self.assertEqual(batched, stepwise)


if __name__ == "__main__":
    unittest.main()
