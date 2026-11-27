"""A streaming inference scheduler over a fixed-size, paged KV cache.

The scheduler owns one shared :class:`~streamsched.pages.PagePool` and one
:class:`~streamsched.prefix_cache.PrefixCache`.  Each request owns a
:class:`~streamsched.page_table.PageTable` listing the pages that hold its
model state (prompt + generated tokens).  Requests are advanced one token at
a time, which is what makes the streams observable and interruptible on a CPU
without a real model.

Lifecycle::

    submit ──> queued ──(first step: prefill)──> running ──> finished
                   │                               │  ▲
                   └──────────── pause ────────────┘  │
                                    resume ───────────┘
    any state except finished ──> cancelled

Semantics worth calling out:

* **Sharing.** A request's prompt is matched against the prefix cache.  The
  matched pages are adopted by reference (their refcount goes up); the rest
  of the prompt is appended.  Full pages completed during decoding are
  published to the cache immediately, so a concurrently running request can
  share them.  The final partial page is published when the request finishes.
* **Copy on divergence.** Adopting a cached *partial* page and then appending
  to it would write into storage someone else still sees.  The append path
  therefore copies the tail page first (copy-on-write) and installs the
  private copy in the request's table.  Full pages never need a copy: a new
  page is allocated for the next block.
* **Pause** keeps every page pinned; the request continues later from exactly
  the same model state (this is asserted by comparing against an
  uninterrupted run in the tests).
* **Cancel** releases exactly the references owned by that request's table.
  Pages also referenced by another request's table or by the prefix cache
  stay alive, untouched, for their other users.  Nothing is published on
  cancellation.
* **Finish** publishes the table (including its partial tail) to the prefix
  cache and then drops the table's references; pages kept alive only by the
  cache remain usable by future requests until :meth:`Scheduler.clear_cache`.
* **Pressure.** When the pool runs dry, allocation evicts least-recently
  completed cached leaf blocks.  Eviction only drops the *cache's* reference:
  every live request keeps its pages and its model state, and a request whose
  pages are all private simply raises :class:`~streamsched.pages.OutOfPages`.

Run ``python -m streamsched`` for an annotated demonstration of all of the
above (sharing, fork/COW, pause/resume, cancel, eviction).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .model import TinyModel
from .page_table import PageTable
from .pages import OutOfPages, Page, PagePool
from .prefix_cache import PrefixCache

__all__ = ["RequestState", "Request", "Scheduler", "SchedulerError", "Stats"]


class SchedulerError(RuntimeError):
    """Raised for invalid scheduler operations."""


class RequestState(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    PAUSED = "paused"
    FINISHED = "finished"
    CANCELLED = "cancelled"

    @property
    def terminal(self) -> bool:
        return self in (RequestState.FINISHED, RequestState.CANCELLED)


@dataclass
class Request:
    """One stream of generated tokens and the cache pages backing it."""

    rid: str
    initial_tokens: Tuple[int, ...]
    max_new_tokens: int
    table: PageTable
    state: RequestState = RequestState.QUEUED
    generated: List[int] = field(default_factory=list)
    prefilled: bool = False
    pages_at_end: Tuple[int, ...] = ()
    """Page ids the request held when it finished or was cancelled."""

    # -- observability -------------------------------------------------- #
    @property
    def num_steps(self) -> int:
        return len(self.generated)

    @property
    def context_len(self) -> int:
        return self.table.length

    def page_ids(self) -> List[int]:
        return [page.pid for page in self.table.pages()]

    def stream(self) -> List[int]:
        return list(self.generated)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"Request({self.rid!r}, state={self.state.value}, "
            f"steps={len(self.generated)}, pages={self.page_ids()})"
        )


@dataclass
class Stats:
    capacity: int
    free_pages: int
    used_pages: int
    cache_blocks: int
    allocations: int
    reclaims: int
    copies: int
    prefix_lookups: int
    prefix_hits: int
    live_requests: int
    states: Dict[str, int]

    def __str__(self) -> str:  # pragma: no cover - demo output
        return (
            f"pages {self.used_pages}/{self.capacity} used "
            f"({self.free_pages} free), cache_blocks={self.cache_blocks}, "
            f"alloc={self.allocations} reclaim={self.reclaims} "
            f"copy={self.copies}, hits={self.prefix_hits}/{self.prefix_lookups}, "
            f"live={self.live_requests} {self.states}"
        )


class Scheduler:
    """CPU-simulated streaming inference over a fixed page pool."""

    def __init__(
        self,
        num_pages: int = 64,
        page_tokens: int = 8,
        *,
        model: Optional[TinyModel] = None,
        retain_cache: bool = True,
    ) -> None:
        self.pool = PagePool(num_pages, page_tokens)
        self.cache = PrefixCache(self.pool)
        self.model = model or TinyModel()
        self.retain_cache = retain_cache
        self.requests: Dict[str, Request] = {}

    # ------------------------------------------------------------------ #
    # request lifecycle
    # ------------------------------------------------------------------ #
    def submit(
        self,
        rid: str,
        prompt: Sequence[int],
        max_new_tokens: int,
        *,
        start_paused: bool = False,
    ) -> Request:
        if rid in self.requests:
            raise SchedulerError(f"request {rid!r} already exists")
        tokens = tuple(int(t) for t in prompt)
        if not tokens:
            raise SchedulerError("prompt must contain at least one token")
        if max_new_tokens < 0:
            raise SchedulerError("max_new_tokens must be >= 0")
        req = Request(
            rid=rid,
            initial_tokens=tokens,
            max_new_tokens=max_new_tokens,
            table=PageTable(self.pool),
            state=RequestState.PAUSED if start_paused else RequestState.QUEUED,
        )
        self.requests[rid] = req
        return req

    def fork(self, parent_rid: str, child_rid: str, max_new_tokens: int) -> Request:
        """Create a child stream that shares the parent's current cache pages.

        The child starts from the parent's exact context.  The child's own
        page table holds references to the same pages; as soon as either side
        appends past the shared partial tail it gets a private copy.

        If the parent has not been prefilled yet its context is loaded first
        (transactionally, via the same path as :meth:`prefill`) so the child
        always starts from a well-defined model state.  The parent's own
        lifecycle state is left untouched: a queued or paused parent stays
        queued or paused and loads its context exactly once.
        """
        parent = self._get(parent_rid)
        if parent.state in (RequestState.FINISHED, RequestState.CANCELLED):
            raise SchedulerError(f"cannot fork a {parent.state.value} request")
        if child_rid in self.requests:
            raise SchedulerError(f"request {child_rid!r} already exists")
        if not parent.prefilled:
            self._load_context(parent)
        context = tuple(parent.table.tokens())
        child = Request(
            rid=child_rid,
            initial_tokens=context,
            max_new_tokens=max_new_tokens,
            table=PageTable(self.pool),
            state=RequestState.QUEUED,
        )
        child.table.assign(parent.table.pages())
        child.prefilled = True
        child.state = RequestState.RUNNING
        self.requests[child_rid] = child
        return child

    def _get(self, rid: str) -> Request:
        try:
            return self.requests[rid]
        except KeyError:
            raise SchedulerError(f"unknown request {rid!r}") from None

    # ------------------------------------------------------------------ #
    # control operations
    # ------------------------------------------------------------------ #
    def pause(self, rid: str) -> Request:
        req = self._get(rid)
        if req.state is RequestState.PAUSED:
            return req
        if req.state is not RequestState.RUNNING and req.state is not RequestState.QUEUED:
            raise SchedulerError(f"cannot pause a {req.state.value} request")
        req.state = RequestState.PAUSED
        return req

    def resume(self, rid: str) -> Request:
        req = self._get(rid)
        if req.state is not RequestState.PAUSED:
            raise SchedulerError(f"cannot resume a {req.state.value} request")
        req.state = RequestState.RUNNING if req.prefilled else RequestState.QUEUED
        return req

    def cancel(self, rid: str) -> Request:
        """Stop the stream and release **only this request's** references.

        Pages shared with other requests (or with the prefix cache) are left
        exactly as they are; their reference counts simply drop by one.
        """
        req = self._get(rid)
        if req.state is RequestState.CANCELLED:
            return req
        if req.state is RequestState.FINISHED:
            raise SchedulerError(f"cannot cancel a finished request {rid!r}")
        req.pages_at_end = tuple(req.page_ids())
        req.table.release_all()
        req.state = RequestState.CANCELLED
        return req

    def _finish(self, req: Request) -> None:
        if self.retain_cache:
            # Publish the partial tail too, so the whole finished context is
            # shareable by the next request with the same prompt.
            self._publish(req, include_partial=True)
        req.pages_at_end = tuple(req.page_ids())
        req.table.release_all()
        req.state = RequestState.FINISHED

    # ------------------------------------------------------------------ #
    # inference
    # ------------------------------------------------------------------ #
    def prefill(self, rid: str) -> Request:
        """Load the request's initial context into its page table.

        Transactional: if the pool is exhausted mid-way, every page the table
        already acquired is released and the request stays ``queued``, so a
        later retry loads the prompt exactly once instead of appending it a
        second time.
        """
        req = self._get(rid)
        if req.prefilled:
            if req.state is RequestState.QUEUED:
                req.state = RequestState.RUNNING
            return req
        if req.state is RequestState.PAUSED:
            raise SchedulerError(f"cannot prefill paused request {rid!r}")
        if req.state.terminal:
            raise SchedulerError(f"cannot prefill {req.state.value} request {rid!r}")
        self._load_context(req)
        req.state = RequestState.RUNNING
        return req

    def _load_context(self, req: Request) -> None:
        """Adopt/infuse the prompt pages without touching lifecycle state.

        Used by :meth:`prefill` and by :meth:`fork` when it needs a parent's
        context that has not been loaded yet.  On pool exhaustion the table
        is rolled back and the request stays unprefilled.
        """
        base = req.initial_tokens
        hit = self.cache.lookup(list(base))
        if hit.pages:
            # assign() takes the table's own reference to every shared page;
            # the cache keeps its reference too, so the pages are owned by
            # both and can never be mutated while shared.
            req.table.assign(hit.pages)
        try:
            for token in base[hit.length :]:
                self._append(req, token)
        except OutOfPages:
            req.table.release_all()
            raise
        req.prefilled = True

    def step(self, rid: str) -> Optional[int]:
        """Advance the stream by one token; returns the token (``None`` if no step).

        ``None`` means the request produced no token this call: it is paused,
        finished, cancelled, or has just reached ``max_new_tokens``.
        """
        req = self._get(rid)
        if req.state is RequestState.QUEUED:
            self.prefill(rid)
        if req.state is not RequestState.RUNNING:
            return None
        if len(req.generated) >= req.max_new_tokens:
            self._finish(req)
            return None
        history = req.table.tokens()
        token = self.model.simulate(req.rid, history, len(req.generated))
        self._append(req, token)
        req.generated.append(token)
        if len(req.generated) >= req.max_new_tokens:
            self._finish(req)
        return token

    def run(self, rid: str, steps: Optional[int] = None) -> List[int]:
        """Run *steps* decode steps, or to completion when *steps* is None.

        Returns only the tokens produced by this call.  A paused or terminal
        request produces nothing.  ``run(rid, 0)`` is still useful: it puts a
        queued request on the compute path (prefill), so it adopts any cached
        prefix without generating.
        """
        req = self._get(rid)
        if steps is not None and steps < 0:
            raise SchedulerError("steps must be >= 0")
        if steps == 0:
            if req.state is RequestState.QUEUED and not req.prefilled:
                self.prefill(rid)
            return []
        start = len(req.generated)
        while not req.state.terminal and req.state is not RequestState.PAUSED:
            if steps is not None and len(req.generated) - start >= steps:
                break
            before = len(req.generated)
            self.step(rid)
            if len(req.generated) == before:
                break  # no progress possible (e.g. just hit max_new_tokens)
        return req.generated[start:]

    def run_all(self, max_rounds: Optional[int] = None) -> Dict[str, List[int]]:
        """Round-robin every runnable request until all are terminal or paused.

        This is the "server loop": one token per request per round, so streams
        advance concurrently exactly like a batched streaming engine.
        """
        produced: Dict[str, List[int]] = {rid: [] for rid in self.requests}
        rounds = 0
        while max_rounds is None or rounds < max_rounds:
            progressed = False
            for rid, req in list(self.requests.items()):
                if req.state in (RequestState.FINISHED, RequestState.CANCELLED):
                    continue
                if req.state is RequestState.PAUSED:
                    continue
                token = self.step(rid)
                if token is not None:
                    produced[rid].append(token)
                    progressed = True
            rounds += 1
            if not progressed:
                break
        return produced

    # ------------------------------------------------------------------ #
    # page plumbing
    # ------------------------------------------------------------------ #
    def _make_room(self) -> None:
        """Evict cached leaf blocks until at least one page is free."""
        while not self.pool.num_free:
            if not self.cache.evict_leaf():
                raise OutOfPages(
                    f"page pool exhausted: all {self.pool.capacity} pages are "
                    "in use by live requests"
                )

    def _allocate(self, owners: int = 1) -> Page:
        """Allocate a page, evicting cached leaf blocks under memory pressure.

        Eviction drops the *prefix cache's* reference to a leaf page, never a
        request's: a page still used by a paused or running request survives
        untouched (its refcount merely drops by one) and simply stops being
        shareable by future requests.  Raises :class:`OutOfPages` if nothing
        is evictable.
        """
        try:
            return self.pool.allocate(owners=owners)
        except OutOfPages:
            self._make_room()
            return self.pool.allocate(owners=owners)

    def _append(self, req: Request, token: int) -> Page:
        """Append one token, copying a shared partial tail page first.

        Allocation goes through :meth:`_allocate`, so a full pool triggers
        prefix-cache eviction before the request fails.
        """
        self._ensure_writable(req)
        try:
            page = req.table.append(token)
        except OutOfPages:
            self._make_room()
            page = req.table.append(token)
        if page.is_full:
            # Publish immediately so concurrent/future requests share it.
            self._publish(req)
        return page

    def _ensure_writable(self, req: Request) -> None:
        page = req.table.last_page
        if page is None or page.is_full or page.refcount == 1:
            return
        private = self.pool.copy_page(page, owners=1, allocate=self._allocate)
        req.table.set_last(private)

    def _publish(self, req: Request, include_partial: bool = False) -> None:
        """Index the request's pages in the prefix cache.

        Called as each page fills (full pages only) and again when the request
        finishes (the partial tail is then indexed as a leaf so the whole
        context becomes shareable).  Pages stay owned by the table during the
        request; the tree takes its own references.
        """
        if not self.retain_cache:
            return
        self.cache.publish(req.table.pages(), include_partial=include_partial)

    # ------------------------------------------------------------------ #
    # cache management / observability
    # ------------------------------------------------------------------ #
    def clear_cache(self) -> int:
        """Drop every prefix-cache reference; returns pages fully reclaimed."""
        before = self.pool.num_free
        self.cache.clear()
        return self.pool.num_free - before

    def stats(self) -> Stats:
        states: Dict[str, int] = {}
        for req in self.requests.values():
            states[req.state.value] = states.get(req.state.value, 0) + 1
        live = sum(
            1 for req in self.requests.values()
            if not req.state.terminal
        )
        return Stats(
            capacity=self.pool.capacity,
            free_pages=self.pool.num_free,
            used_pages=self.pool.num_used,
            cache_blocks=self.cache.num_blocks(),
            allocations=self.pool.total_allocations,
            reclaims=self.pool.total_reclaims,
            copies=self.pool.total_copies,
            prefix_lookups=self.cache.lookups,
            prefix_hits=self.cache.hits,
            live_requests=live,
            states=states,
        )

    def check_invariants(self) -> None:
        """Assert pool, page-table, and prefix-cache accounting all agree."""
        tables = [
            req.table for req in self.requests.values() if not req.state.terminal
        ]
        expected: Dict[int, int] = {}
        for table in tables:
            for page in table.pages():
                expected[page.pid] = expected.get(page.pid, 0) + 1
        for page in self.cache.reachable_pages():
            expected[page.pid] = expected.get(page.pid, 0) + 1
        for pid, page in enumerate(self.pool.pages):
            want = expected.get(pid, 0)
            if page.refcount != want:
                raise AssertionError(
                    f"page {pid}: refcount {page.refcount} != expected {want} "
                    f"(table+cache references)"
                )
        self.cache.check()
        self.pool.check(tables)
