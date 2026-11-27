"""Fixed-size cache pages and the reference-counted pool that owns them.

Every page belongs to exactly one :class:`PagePool`.  A page records the token
ids physically stored in its slots (``tokens``) and how many slots are valid
(``length``).  Partially filled pages are first-class: they can be shared, and
the moment a writer wants to extend one it must copy it (copy-on-write).

References come from two places:

* every :class:`~streamsched.page_table.PageTable` holds exactly one
  reference to each page it lists;
* the :class:`~streamsched.prefix_cache.PrefixCache` holds one reference to
  each page it indexes.

A page returns to the free list the instant its count drops to zero.  Pages
with ``refcount > 1`` are immutable in practice: :meth:`Page.contents` is
snapshotted when the count first exceeds one, and :meth:`PagePool.check`
verifies that a shared page's contents never changed.  The only writer
(:meth:`~streamsched.page_table.PageTable.append`) additionally refuses to
write into a page whose count is not exactly one.

This is the mechanism behind "sharing prefixes, copying on divergence":
sharing is just a reference and copying is :meth:`PagePool.copy_page`.
"""

from __future__ import annotations

from typing import Callable, Dict, Iterable, List, Optional, Set, Tuple

__all__ = ["Page", "PagePool", "OutOfPages"]


class OutOfPages(RuntimeError):
    """Raised when a page cannot be obtained from the pool."""


class Page:
    """One fixed-size block of the inference cache."""

    __slots__ = ("pid", "tokens", "length", "refcount", "frozen")

    def __init__(self, pid: int, page_tokens: int) -> None:
        self.pid = pid
        self.tokens: List[Optional[int]] = [None] * page_tokens
        self.length = 0
        self.refcount = 0
        # Snapshot taken when the page becomes shared; None while private.
        self.frozen: Optional[Tuple[int, ...]] = None

    @property
    def size(self) -> int:
        return len(self.tokens)

    @property
    def is_full(self) -> bool:
        return self.length == len(self.tokens)

    def contents(self) -> Tuple[int, ...]:
        """Hashable snapshot of the valid slots."""
        return tuple(t for t in self.tokens[: self.length] if t is not None)

    def pids(self) -> int:  # pragma: no cover - convenience alias
        return self.pid

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"Page(pid={self.pid}, refs={self.refcount}, len={self.length}, "
            f"tokens={self.tokens})"
        )


class PagePool:
    """A fixed-capacity pool of pages shared by every request on a server."""

    def __init__(self, num_pages: int, page_tokens: int) -> None:
        if num_pages <= 0 or page_tokens <= 0:
            raise ValueError("num_pages and page_tokens must be positive")
        self.page_tokens = page_tokens
        self.pages: List[Page] = [Page(i, page_tokens) for i in range(num_pages)]
        # pop() takes from the end, so seed low ids on top for readable demos.
        self.free_pages: List[int] = list(range(num_pages - 1, -1, -1))
        self.total_allocations = 0
        self.total_reclaims = 0
        self.total_copies = 0

    # ------------------------------------------------------------------ #
    # capacity
    # ------------------------------------------------------------------ #
    @property
    def capacity(self) -> int:
        return len(self.pages)

    @property
    def num_free(self) -> int:
        return len(self.free_pages)

    @property
    def num_used(self) -> int:
        return self.capacity - self.num_free

    def page(self, pid: int) -> Page:
        return self.pages[pid]

    def refcount(self, pid: int) -> int:
        return self.pages[pid].refcount

    # ------------------------------------------------------------------ #
    # ownership
    # ------------------------------------------------------------------ #
    def allocate(self, owners: int = 1) -> Page:
        """Take a page from the free list and give it *owners* references."""
        if owners < 1:
            raise ValueError("a page must be allocated with at least one owner")
        if not self.free_pages:
            raise OutOfPages(
                f"page pool exhausted: all {self.capacity} pages are in use"
            )
        page = self.pages[self.free_pages.pop()]
        assert page.refcount == 0 and page.length == 0
        page.tokens = [None] * self.page_tokens
        page.length = 0
        page.refcount = owners
        page.frozen = page.contents() if owners > 1 else None
        self.total_allocations += 1
        return page

    def addref(self, page: Page) -> None:
        """Add one reference; a page crossing into shared state is frozen."""
        if page.refcount <= 0:
            raise AssertionError(f"addref on unreferenced page {page.pid}")
        page.refcount += 1
        if page.refcount == 2:
            page.frozen = page.contents()

    def release(self, page: Page) -> None:
        """Drop one reference; a page with zero references returns to the pool."""
        if page.refcount <= 0:
            raise AssertionError(f"double release of page {page.pid}")
        page.refcount -= 1
        if page.refcount == 1:
            page.frozen = None
        elif page.refcount == 0:
            page.tokens = [None] * self.page_tokens
            page.length = 0
            page.frozen = None
            self.free_pages.append(page.pid)
            self.total_reclaims += 1

    def copy_page(
        self,
        src: Page,
        owners: int = 1,
        allocate: Optional[Callable[[int], Page]] = None,
    ) -> Page:
        """Allocate a private copy of *src* — the copy-on-write step.

        *allocate* lets a scheduler interpose its own allocation policy (e.g.
        evicting cache entries under memory pressure) without this module
        needing to know about the prefix cache.
        """
        if owners < 1:
            raise ValueError("owners must be >= 1")
        dst = (allocate or self.allocate)(owners)
        dst.tokens = list(src.tokens)
        dst.length = src.length
        dst.frozen = dst.contents() if owners > 1 else None
        self.total_copies += 1
        return dst

    # ------------------------------------------------------------------ #
    # diagnostics
    # ------------------------------------------------------------------ #
    def free_page_ids(self) -> Set[int]:
        return set(self.free_pages)

    def check(self, tables: Iterable["object"] = ()) -> None:
        """Verify allocator accounting, page contents and table ownership."""
        tables = list(tables)
        for pid, page in enumerate(self.pages):
            assert 0 <= page.length <= self.page_tokens, f"page {pid} bad length"
            if page.refcount == 0:
                assert pid in self.free_pages, f"page {pid} unreferenced but not free"
                assert page.length == 0, f"free page {pid} has length {page.length}"
                assert all(t is None for t in page.tokens), f"dirty free page {pid}"
                assert page.frozen is None
            else:
                assert pid not in self.free_pages, f"page {pid} referenced but free"
                assert all(t is not None for t in page.tokens[: page.length]), (
                    f"page {pid} has holes inside its valid length"
                )
                assert all(t is None for t in page.tokens[page.length :]), (
                    f"page {pid} has data past its length"
                )
                if page.refcount > 1:
                    assert page.frozen is not None, (
                        f"shared page {pid} was never frozen"
                    )
                    assert page.contents() == page.frozen, (
                        f"shared page {pid} mutated after being frozen: "
                        f"{page.frozen} -> {page.contents()}"
                    )
        assert len(set(self.free_pages)) == len(self.free_pages), "duplicate free page"
        owners: Dict[int, int] = {}
        for table in tables:
            for page in table.pages():  # type: ignore[attr-defined]
                owners[page.pid] = owners.get(page.pid, 0) + 1
        for pid, count in owners.items():
            assert self.pages[pid].refcount >= count, (
                f"page {pid} refcount {self.pages[pid].refcount} < table refs {count}"
            )
