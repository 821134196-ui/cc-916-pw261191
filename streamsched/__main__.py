"""Annotated demonstration of the paged streaming scheduler.

Run::

    python -m streamsched

Everything printed is derived from the real scheduler: page ids are the
physical pages of the shared pool, refcounts come from the pool, and the
token streams are what the simulated model produced.
"""

from __future__ import annotations

from typing import Dict, List

from .scheduler import RequestState, Scheduler


def _rule(title: str) -> None:
    print()
    print("=" * 72)
    print(title)
    print("=" * 72)


def _show(s: Scheduler, label: str = "") -> None:
    print(f"  [{label}] {s.stats()}")


def demo_sharing() -> None:
    _rule("1. identical prompts share physical pages")
    s = Scheduler(num_pages=16, page_tokens=4)
    prompt = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19]
    s.submit("ask-A", prompt, 0)
    s.run("ask-A")
    _show(s, "after A")
    a_pages = s.requests["ask-A"].pages_at_end
    print(f"  A held pages {a_pages}, still owned by the prefix cache")

    s.submit("ask-B", prompt, 0)
    s.run("ask-B")
    _show(s, "after B")
    b_pages = s.requests["ask-B"].pages_at_end
    shared = sorted(set(a_pages) & set(b_pages))
    print(f"  B held pages {b_pages}; reused pages {shared} with no copy")
    s.check_invariants()


def demo_divergence() -> None:
    _rule("2. same prompt, different outputs: copy-on-write at divergence")
    s = Scheduler(num_pages=32, page_tokens=4, retain_cache=False)
    s.submit("req-1", [1, 2, 3, 4, 5, 6], 6)
    s.run("req-1", steps=1)
    s.fork("req-1", "req-2", 6)
    print(f"  before writes both share pages {s.requests['req-1'].page_ids()}")
    out1 = s.run("req-1", steps=2)
    out2 = s.run("req-2", steps=2)
    print(f"  req-1 pages {s.requests['req-1'].page_ids()}  tokens "
          f"{s.requests['req-1'].table.tokens()}")
    print(f"  req-2 pages {s.requests['req-2'].page_ids()}  tokens "
          f"{s.requests['req-2'].table.tokens()}")
    print(f"  copies performed: {s.pool.total_copies}")
    print(f"  outputs diverge: {out1} vs {out2}")
    s.check_invariants()


def demo_pause_cancel() -> None:
    _rule("3. pause/resume keeps state; cancel releases only its own refs")
    s = Scheduler(num_pages=24, page_tokens=4, retain_cache=False)
    s.submit("slow", [1, 2, 3, 4, 5], 6)
    first = s.run("slow", steps=2)
    s.pause("slow")
    pinned = s.requests["slow"].page_ids()
    print(f"  paused with pages {pinned}; free pages {s.pool.num_free}")
    s.submit("temp", [9, 9, 9, 9, 9, 9, 9], 10)
    s.run("temp", steps=1)
    temp_pages = s.requests["temp"].page_ids()
    print(f"  temp pages {temp_pages}")
    s.cancel("temp")
    print(f"  temp cancelled -> free pages {s.pool.num_free}; "
          f"slow refs {[s.pool.refcount(p) for p in pinned]}")
    s.resume("slow")
    rest = s.run("slow")
    print(f"  slow resumed: {first + rest} (state preserved exactly)")
    s.check_invariants()


def demo_eviction() -> None:
    _rule("4. bounded memory: cached blocks are evicted before live requests")
    s = Scheduler(num_pages=6, page_tokens=4, retain_cache=True)
    s.submit("old", list(range(12)), 0)
    s.run("old")
    print(f"  after old finished: {s.stats()}")
    s.submit("new", list(range(100, 112)), 3)
    out = s.run("new")
    print(f"  new produced {len(out)} tokens under the same 6-page pool")
    print(f"  final: {s.stats()}")
    s.check_invariants()


def main() -> None:
    demo_sharing()
    demo_divergence()
    demo_pause_cancel()
    demo_eviction()
    print()


if __name__ == "__main__":
    main()
